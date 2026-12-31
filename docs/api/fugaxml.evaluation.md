# `fugaxml.evaluation`

Evaluation with CapyMOA's interface: evaluators, `prequential_evaluation`
and its results object.

## `AnomalyDetectionEvaluator`

```python
AnomalyDetectionEvaluator(schema: Schema = None, window_size=None, max_windows: int | None = None)
```

AUC of anomaly scores (`capymoa.evaluation.AnomalyDetectionEvaluator`).

`update(y_target_index, score)` takes the true label index (1 = anomaly)
and the detector's score. Only `instances` and `auc` are computed (the
same AUC value as CapyMOA's, ties counted as half); CapyMOA's other
columns (s_auc, Accuracy, Kappa, G-Mean, ...) are not implemented.

Memory: the AUC of the whole stream is exact, so every label and score
is kept, 9 bytes per instance (a 64-bit score and a one-byte label).
Use `AnomalyDetectionWindowedEvaluator` for a bounded evaluator. Every
`window_size` instances a row of metrics is added to `result_windows`;
`max_windows` keeps only the last that many rows (default: all, two
numbers per row).

| Method | What it does |
|---|---|
| `auc()` | Area under the ROC curve of the scores against the labels, between 0 and 1 (ties count as half). |
| `get_instances_seen() -> int` | Number of scores added so far. |
| `metrics() -> list[float]` | `[instances, auc]`: the instances seen and the area under the ROC curve of the scores kept (NaN before the first one, or while one of the two classes is absent). |
| `metrics_dict() -> dict` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header() -> list[str]` | Names of the values of `metrics()`: "instances" and "auc". |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `update(y_target_index: int, score: float) -> None` | Add the true class index of one instance (1 = anomaly) and the score the detector gave it. ValueError if the index is not a class of the schema. With `window_size`, a row of metrics is added to `result_windows` every that many instances. |

## `AnomalyDetectionWindowedEvaluator`

```python
AnomalyDetectionWindowedEvaluator(schema: Schema = None, window_size=1000, max_windows: int | None = None)
```

AUC over the last `window_size` instances, recorded every `window_size`.

Memory is bounded: only the last `window_size` labels and scores are
kept. `result_windows` grows by one row per window unless `max_windows`
limits it.

| Method | What it does |
|---|---|
| `auc()` | The AUC of each recorded window, as a list. |
| `get_instances_seen() -> int` | Number of scores added so far. |
| `metrics() -> list[float]` | `[instances, auc]`: the instances seen and the area under the ROC curve of the scores kept (NaN before the first one, or while one of the two classes is absent). |
| `metrics_dict() -> dict` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header() -> list[str]` | Names of the values of `metrics()`: "instances" and "auc". |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `update(y_target_index: int, score: float) -> None` | Add the true class index of one instance (1 = anomaly) and the score the detector gave it. ValueError if the index is not a class of the schema. With `window_size`, a row of metrics is added to `result_windows` every that many instances. |

## `ClassificationEvaluator`

```python
ClassificationEvaluator(schema: Schema = None, window_size=None, allow_abstaining=True, moa_evaluator=None)
```

Cumulative classification metrics (`capymoa.evaluation.ClassificationEvaluator`).

With `window_size`, a copy of the cumulative metrics is recorded every
`window_size` instances (`metrics_per_window()`).

| Method | What it does |
|---|---|
| `accuracy()` | Percentage of instances predicted correctly. |
| `confusion_matrix() -> np.ndarray` | `[truth, predicted]` counts (fugaxml extra). |
| `f1_score()` | The `f1_score` column: the micro-averaged F1 as a percentage, which with one class per instance is the accuracy. The mean over the classes is the column `F1 Score macro (percent)`, and `f1_score_<i>` is that of class i. |
| `get_instances_seen()` | Number of predictions scored so far. |
| `kappa()` | Cohen's kappa as a percentage: accuracy corrected for the agreement expected by chance. |
| `kappa_m()` | Kappa M as a percentage: accuracy compared with always predicting the majority class. |
| `kappa_t()` | Temporal kappa as a percentage: accuracy compared with always predicting the previous label. |
| `metrics()` | The current metrics as a list in the order of `metrics_header()`. All but `instances` and `roc_auc` are percentages. |
| `metrics_dict()` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header()` | Names of the values of `metrics()`, in order; the per-class columns end in the class index. |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `precision()` | The `precision` column: the micro-averaged precision as a percentage, which with one class per instance is the accuracy. The mean over the classes is `Precision macro (percent)`, and `precision_<i>` is that of class i. |
| `recall()` | The `recall` column: the micro-averaged recall as a percentage, which with one class per instance is the accuracy. The mean over the classes is `Recall macro (percent)`, and `recall_<i>` is that of class i. |
| `roc_auc()` | ROC AUC of the classes predicted, for a binary problem: (sensitivity + specificity) / 2, between 0 and 1. NaN unless there are exactly two classes and both have occurred. |
| `update(y_target_index: int, y_pred_index: int \| None)` | Score one prediction: the index of the true class and the index predicted. None, and with `allow_abstaining` an index that is not a class, is an abstention, scored as a prediction of class 0. TypeError if an index is not an integer; ValueError for an invalid prediction when abstaining is not allowed. |

## `ClassificationWindowedEvaluator`

```python
ClassificationWindowedEvaluator(schema=None, window_size=1000)
```

Metrics over the last `window_size` instances, recorded every
`window_size` instances (`capymoa.evaluation.ClassificationWindowedEvaluator`).

As in CapyMOA, `accuracy()`, `kappa()`... return one value per recorded
window, `metrics()` describes the current window, and the `instances`
column counts all instances seen so far.

| Method | What it does |
|---|---|
| `accuracy()` | Accuracy (percentage) of each recorded window, as a list. |
| `confusion_matrix() -> np.ndarray` | `[truth, predicted]` counts (fugaxml extra). |
| `f1_score()` | The `f1_score` column of each recorded window, as a list (see `ClassificationEvaluator.f1_score`). |
| `get_instances_seen()` | Number of predictions scored so far. |
| `kappa()` | Cohen's kappa (percentage) of each recorded window, as a list. |
| `kappa_m()` | Kappa M (percentage) of each recorded window, as a list. |
| `kappa_t()` | Temporal kappa (percentage) of each recorded window, as a list. |
| `metrics()` | The metrics of the current window, in the order of `metrics_header()`; `instances` counts all the instances seen and `roc_auc` is that of the whole stream. |
| `metrics_dict()` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header()` | Names of the values of `metrics()`, in order; the per-class columns end in the class index. |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `precision()` | The `precision` column of each recorded window, as a list (see `ClassificationEvaluator.precision`). |
| `recall()` | The `recall` column of each recorded window, as a list (see `ClassificationEvaluator.recall`). |
| `roc_auc()` | The `roc_auc` recorded with each window, as a list: that of the stream up to the end of the window. |
| `update(y_target_index: int, y_pred_index: int \| None)` | Score one prediction (see `ClassificationEvaluator.update`); every `window_size` instances the metrics of the window are recorded. RuntimeError if this evaluator is the result of a finished evaluation. |

## `ClusteringEvaluator`

```python
ClusteringEvaluator(update_interval=1000)
```

Stores the clusterer's macro- and micro-clustering results every
`update_interval` instances (`capymoa.evaluation.ClusteringEvaluator`,
ported from CapyMOA, BSD-3-Clause). Like CapyMOA's, it computes no
quality metric. Call `update(clusterer)` once per trained instance.

| Method | What it does |
|---|---|
| `get_clusterer_name()` | `str()` of the clusterer of the first `update`; None before it. |
| `get_instances_seen()` | Number of calls to `update` so far. |
| `get_measurements()` | The stored clustering results: a dict with the lists "macro" and "micro". |
| `get_update_interval()` | The `update_interval` given at construction. |
| `metrics()` | The stored clustering results as two lists, in the order of `metrics_header()`. |
| `metrics_header()` | The keys of the measurements: "macro" and "micro". |
| `update(clusterer)` | Count one instance; every `update_interval` calls, store the macro- and micro-clustering results that `clusterer` implements and that are not empty. |

## `DelayedLabels`

```python
DelayedLabels(learner, schema: Schema, max_pending: int = 10000, max_age: int | None = None, window_size: int | None = None, max_delay=None, deduplicate: int = 0, hold_labels: int = 0, on_metric=None)
```

Evaluation and learning when labels arrive after the predictions,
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

| Method | What it does |
|---|---|
| `from_checkpoint(directory, learner=None, on_metric=None)` | The session saved by `save_checkpoint`, ready to continue. |
| `gauges() -> dict` | Levels to read when a monitoring system asks: `pending` and `held` (observations and labels waiting), `pending_bytes` (the attribute values of the waiting observations; it visits them all), `label_coverage` (the share of the predictions made that have been labelled; None before the first), `mean_delay_seconds` (None without timestamps) and `model_bytes` when the learner says its size. |
| `label(key, y, timestamp=None) -> bool` | The label of the observation `key`: a class index, a number for regression or a 0/1 vector for a multi-label schema. False if that observation is not waiting (expired, never predicted, or already labelled). An invalid label raises `ValueError` before anything changes. |
| `predict(key, instance, timestamp=None)` | The learner's prediction for `instance`, remembered under `key`. |
| `save_checkpoint(directory, position=None, owner=None, keep_previous: bool = True) -> None` | Writes the session into `directory`: the learner (with its own `save_checkpoint(path)` or `save(path)` if it has one, else pickled), the waiting observations with their predictions and contexts, the held labels, the metrics, the counters and the clock. |

## `MultiLabelEvaluator`

```python
MultiLabelEvaluator(schema: Schema = None, window_size=None)
```

Cumulative metrics for multi-label classification, as percentages:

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
(None) counts as all zeros.

| Method | What it does |
|---|---|
| `exact_match()` | Percentage of instances with every label right. |
| `get_instances_seen() -> int` | Number of instances added so far. |
| `hamming_loss()` | Percentage of (instance, label) decisions that are wrong. |
| `macro_f1()` | Mean of the F1 of the labels that have one, as a percentage. |
| `metrics() -> list[float]` | The current metrics as a list: `[instances, macro_f1, micro_f1, hamming_loss, exact_match]`, the last four as percentages (NaN before the first instance). |
| `metrics_dict() -> dict` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header() -> list[str]` | Names of the values of `metrics()`, in order. |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `micro_f1()` | One F1 over every (instance, label) decision, as a percentage. |
| `per_label_f1() -> np.ndarray` | The F1 of each label as a percentage (NaN for a label with no positive, true or predicted); an empty array before the first instance. |
| `update(y, y_pred) -> None` | Add the 0/1 vector of true labels of one instance and the 0/1 vector predicted (None counts as all zeros). ValueError if they are not vectors of whole numbers. With `window_size`, a row of metrics is added to `result_windows` every that many instances. |

## `MultiLabelProbabilisticEvaluator`

```python
MultiLabelProbabilisticEvaluator(schema: Schema = None, bins: int = 1000, calibration_bins: int = 10)
```

Metrics of the probabilities a multi-label learner gives: those of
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
`calibration_bins` these are.

| Method | What it does |
|---|---|
| `get_instances_seen() -> int` | Number of instances added so far. |
| `metrics() -> list[float]` | `[instances, macro_roc_auc, macro_pr_auc, macro_brier, macro_log_loss, macro_ece]`: each metric is the mean over the labels where it is defined (NaN if there is none). |
| `metrics_dict() -> dict` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header() -> list[str]` | Names of the values of `metrics()`, in order. |
| `per_label()` | One row per label: how many times it was known, and its metrics. |
| `update(y, proba) -> None` | Add the 0/1 vector of true labels of one instance and the vector of probabilities, one per label (None counts as 0.5 for every label). A label below 0 in `y` is unknown and is left out. ValueError if the two do not have the same shape or the number of labels changes. |

## `MultiLabelWindowedEvaluator`

```python
MultiLabelWindowedEvaluator(schema: Schema = None, window_size=1000)
```

The same metrics over the last `window_size` instances; one row is
recorded every `window_size` instances and the methods return the column.

| Method | What it does |
|---|---|
| `exact_match()` | The `exact_match` of each recorded window, as a list. |
| `get_instances_seen() -> int` | Number of instances added so far. |
| `hamming_loss()` | The `hamming_loss` of each recorded window, as a list. |
| `macro_f1()` | The `macro_f1` of each recorded window, as a list. |
| `metrics() -> list[float]` | The current metrics as a list: `[instances, macro_f1, micro_f1, hamming_loss, exact_match]`, the last four as percentages (NaN before the first instance). |
| `metrics_dict() -> dict` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header() -> list[str]` | Names of the values of `metrics()`, in order. |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `micro_f1()` | The `micro_f1` of each recorded window, as a list. |
| `per_label_f1() -> np.ndarray` | The F1 of each label as a percentage (NaN for a label with no positive, true or predicted); an empty array before the first instance. |
| `update(y, y_pred) -> None` | Add the true and the predicted 0/1 vectors of one instance (None counts as all zeros); the instance that leaves the window stops counting. Every `window_size` instances a row is recorded. |

## `PrequentialResults`

```python
PrequentialResults(learner: str | None = None, stream: Stream = None, wallclock: float | None = None, cpu_time: float | None = None, max_instances: int | None = None, cumulative_evaluator=None, windowed_evaluator=None, ground_truth_y: np.ndarray | None = None, predictions: np.ndarray | None = None, other_metrics: dict | None = None, protocol: str = 'instance')
```

Outcome of `prequential_evaluation` (`capymoa.evaluation.results.PrequentialResults`).

| Method | What it does |
|---|---|
| `cpu_time()` | CPU time of the process during the evaluation, in seconds. |
| `ground_truth_y() -> np.ndarray \| None` | The targets of the instances evaluated, in order, or None if they were not stored. |
| `max_instances()` | The `max_instances` the evaluation was asked for (None: the whole stream). |
| `metrics_per_window()` | The `metrics_per_window()` of the windowed evaluator: one row per window, as a pandas DataFrame. |
| `other_metrics()` | The `other_metrics` given at construction (None unless the caller passed some). |
| `predictions() -> np.ndarray \| None` | The predictions (the scores, for anomaly detection) in order, or None if they were not stored. |
| `wallclock()` | Elapsed time of the evaluation, in seconds. |
| `write_to_file(path: str = './', directory_name: str \| None = None)` | Write `cumulative_results.csv`, `windowed_results.csv` and, when stored, `ground_truth_y_and_predictions.csv` into a new directory. |

## `ProbabilisticEvaluator`

```python
ProbabilisticEvaluator(schema: Schema = None, window_size: int | None = None, positive: int = 1, bins: int = 1000, calibration_bins: int = 10, max_windows: int | None = None)
```

Metrics of the probabilities a classifier gives, for a binary target.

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

| Method | What it does |
|---|---|
| `brier()` | Brier score: the mean squared difference between the probability and the outcome (lower is better). |
| `calibration()` | One row per interval of probability that had instances: the mean probability given, the fraction that were positive, and how many. |
| `ece()` | Expected calibration error: the mean distance between the probability given and the frequency observed, over `calibration_bins` intervals. |
| `get_instances_seen() -> int` | Number of instances added so far. |
| `log_loss()` | Mean negative log-likelihood of the outcomes (lower is better). |
| `metrics() -> list[float]` | The current metrics as a list: `[instances, roc_auc, pr_auc, brier, log_loss, ece]`. |
| `metrics_dict() -> dict` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header() -> list[str]` | Names of the values of `metrics()`, in order. |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `pr_auc()` | Area under the precision-recall curve (average precision). |
| `roc_auc()` | Area under the ROC curve of the probabilities: how often a positive instance gets a higher probability than a negative one. |
| `update(y, proba) -> None` | Add the true class of one instance and the probability given: that of the positive class, or the vector of class probabilities (None or all zeros: no answer, counted as 0.5). With `window_size`, a row of metrics is added to `result_windows` every that many instances. |

## `ProbabilisticWindowedEvaluator`

```python
ProbabilisticWindowedEvaluator(schema: Schema = None, window_size: int | None = None, positive: int = 1, bins: int = 1000, calibration_bins: int = 10, max_windows: int | None = None)
```

`ProbabilisticEvaluator` over the last `window_size` instances, exact.

| Method | What it does |
|---|---|
| `brier()` | Brier score: the mean squared difference between the probability and the outcome (lower is better). |
| `calibration()` | One row per interval of probability that had instances: the mean probability given, the fraction that were positive, and how many. |
| `ece()` | Expected calibration error: the mean distance between the probability given and the frequency observed, over `calibration_bins` intervals. |
| `get_instances_seen() -> int` | Number of instances added so far. |
| `log_loss()` | Mean negative log-likelihood of the outcomes (lower is better). |
| `metrics() -> list[float]` | The current metrics as a list: `[instances, roc_auc, pr_auc, brier, log_loss, ece]`. |
| `metrics_dict() -> dict` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header() -> list[str]` | Names of the values of `metrics()`, in order. |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `pr_auc()` | Area under the precision-recall curve (average precision). |
| `roc_auc()` | Area under the ROC curve of the probabilities: how often a positive instance gets a higher probability than a negative one. |
| `update(y, proba) -> None` | Add the true class of one instance and the probability given: that of the positive class, or the vector of class probabilities (None or all zeros: no answer, counted as 0.5). With `window_size`, a row of metrics is added to `result_windows` every that many instances. |

## `RegressionEvaluator`

```python
RegressionEvaluator(schema: Schema = None, window_size=None, max_windows: int | None = None)
```

Cumulative regression metrics (`capymoa.evaluation.RegressionEvaluator`).

Definitions are MOA's: `rmae`, `rrmse` and `r2` compare the model with
the mean of the targets seen before each instance, and `adjusted_r2`
counts the target among the attributes.

| Method | What it does |
|---|---|
| `adjusted_r2()` | `r2` adjusted for the number of attributes, the target counted among them (1 if there is no schema). |
| `get_instances_seen() -> int` | Number of predictions added so far. |
| `mae()` | Mean absolute error, in the units of the target. |
| `metrics() -> list[float]` | The current metrics as a list: `[instances, mae, rmse, rmae, rrmse, r2, adjusted_r2]`. |
| `metrics_dict() -> dict` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header() -> list[str]` | Names of the values of `metrics()`, in order. |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `r2()` | Coefficient of determination: 1 minus the sum of squared errors divided by that of predicting the mean of the targets seen before each instance. |
| `rmae()` | Relative MAE: the sum of absolute errors divided by that of predicting the mean of the targets seen before each instance. Below 1 the model is better than that mean. |
| `rmse()` | Root of the mean squared error, in the units of the target. |
| `rrmse()` | Relative RMSE: the root of the sum of squared errors divided by that of predicting the mean of the targets seen before each instance. |
| `update(y: float, y_pred: float \| None) -> None` | Add one target and its prediction (None counts as a prediction of 0.0). ValueError if the target is not finite. With `window_size`, a row of metrics is added to `result_windows` every that many instances. |
| `update_many(y, y_pred) -> None` | `update` for arrays of targets and predictions, in order. |

## `RegressionWindowedEvaluator`

```python
RegressionWindowedEvaluator(schema: Schema = None, window_size=1000, max_windows: int | None = None)
```

Regression metrics over a sliding window of the last `window_size`
instances (`capymoa.evaluation.RegressionWindowedEvaluator`); one row is
recorded every `window_size` instances.

| Method | What it does |
|---|---|
| `adjusted_r2()` | The `adjusted_r2` of each recorded window, as a list. |
| `get_instances_seen() -> int` | Number of predictions added so far. |
| `mae()` | The `mae` of each recorded window, as a list. |
| `metrics() -> list[float]` | The current metrics as a list: `[instances, mae, rmse, rmae, rrmse, r2, adjusted_r2]`. |
| `metrics_dict() -> dict` | The current metrics as a dict: name of `metrics_header()` -> value of `metrics()`. |
| `metrics_header() -> list[str]` | Names of the values of `metrics()`, in order. |
| `metrics_per_window()` | The rows of `result_windows` as a pandas DataFrame, one column per metric (needs pandas). |
| `r2()` | The `r2` of each recorded window, as a list. |
| `rmae()` | The `rmae` of each recorded window, as a list. |
| `rmse()` | The `rmse` of each recorded window, as a list. |
| `rrmse()` | The `rrmse` of each recorded window, as a list. |
| `update(y: float, y_pred: float \| None) -> None` | Add one target and its prediction (None counts as a prediction of 0.0). ValueError if the target is not finite. With `window_size`, a row of metrics is added to `result_windows` every that many instances. |
| `update_many(y, y_pred) -> None` | `update` for arrays of targets and predictions, in order. |

## `continual_metrics`

```python
continual_metrics(accuracy, baseline=None, reference=None) -> dict
```

Forgetting and plasticity of a learner trained on a sequence of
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

## `prequential_evaluation`

```python
prequential_evaluation(stream: Stream, learner, max_instances: int | None = None, window_size: int | None = 1000, store_predictions: bool = False, store_y: bool = False, optimise: bool = True, restart_stream: bool = True, progress_bar: bool = False, batch_size: int = 1, on_window=None, max_windows: int | None = None) -> PrequentialResults
```

Test-then-train evaluation with cumulative and windowed metrics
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

## `prequential_evaluation_anomaly`

```python
prequential_evaluation_anomaly(stream: Stream, learner, max_instances: int | None = None, window_size: int | None = 1000, optimise: bool = True, store_predictions: bool = False, store_y: bool = False, progress_bar: bool = False) -> "'PrequentialResults'"
```

Score each instance, then train on it (`capymoa.evaluation.prequential_evaluation_anomaly`).
The stream's class (index 1 = anomaly) is used only for the AUC.

## `prequential_evaluation_multiple_learners`

```python
prequential_evaluation_multiple_learners(stream: Stream, learners: dict, max_instances: int | None = None, window_size: int | None = 1000, store_predictions: bool = False, store_y: bool = False, batch_size: int = 1) -> dict[str, PrequentialResults]
```

Evaluate several learners on the same stream, all with the same
protocol (see `prequential_evaluation`); returns `{name: results}`.

## `write_results_to_files`

```python
write_results_to_files(path: str | None = None, results=None, file_name: str | None = None, directory_name: str | None = None)
```

Write evaluation results as CSV under `path` (default "./"). A `ClassificationEvaluator` gives
`cumulative_results.csv` and a `ClassificationWindowedEvaluator` `windowed_results.csv` (`file_name`
changes the name); a `PrequentialResults` gives a new directory `directory_name` (default
"prequential_results") with both and, when stored, `ground_truth_y_and_predictions.csv`. ValueError if
`results` is None or the directory exists; TypeError for any other kind of results.
