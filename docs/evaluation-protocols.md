# Evaluation protocols: per instance, in blocks, and with delayed labels

How a model is tested on a stream changes what its score means. This page
covers the three ways FugaxML offers and when each one is the honest one.

| Protocol | A prediction may use | Use it when |
|---|---|---|
| Per instance (default) | every label before that instance | labels arrive right after each prediction |
| In blocks of N | the labels before the start of its block | labels arrive in batches, or the model is too slow to call per instance |
| Delayed labels | the labels that had arrived when it was made | labels arrive late, out of order, or never |

Scores from different protocols are not comparable: a model tested per
instance has seen more labels at every prediction than the same model tested
in blocks. Every result says which protocol produced it (`results.protocol`).

Everything here works with any learner that has `predict(instance)` and
`train(instance)`. Nothing needs an optional package.

## Per instance and in blocks

`prequential_evaluation` takes the protocol in `batch_size`:

```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream.generator import SEA

stream = SEA()
schema = stream.get_schema()

per_instance = prequential_evaluation(stream, HoeffdingTree(schema), max_instances=20_000)
in_blocks = prequential_evaluation(stream, HoeffdingTree(schema), max_instances=20_000, batch_size=500)

for results in (per_instance, in_blocks):
    print(f"{results.protocol:14s} accuracy {results.cumulative.accuracy():.2f}")
```

<!-- output -->
```text
instance       accuracy 87.14
blocks of 500  accuracy 86.02
```

With `batch_size=500` the evaluator:

1. takes the next 500 instances;
2. asks the model for all 500 predictions (in one call to
   `learner.predict_batch(X)` if the learner has that method, otherwise one
   `predict` per instance);
3. only then gives the model the 500 labels, in order.

So no prediction in a block has seen a label of its own block. The fast path
in Rust is used for `batch_size=1` only; blocks run in Python.

`prequential_evaluation_multiple_learners(..., batch_size=N)` applies the same
protocol to every learner, so that they can be compared with each other.

| Parameter | Default | Meaning |
|---|---|---|
| `batch_size` | 1 | 1: per instance. N > 1: blocks of N (the last block may be shorter). Less than 1 raises `ValueError`. |
| `on_window` | `None` | A function called with the windowed metrics (a dict) every `window_size` instances, as soon as they are computed, and once more for a shorter last window. |
| `max_windows` | `None` | Keep only the last that many rows of metrics in the evaluators. `None` keeps all. |
| `store_predictions`, `store_y` | `False` | Keep every prediction and target. Without them nothing grows with the stream, so a source without an end can be evaluated ([example](examples/pipelines.md#any-source-read-once)). |
| `results.protocol` | | `"instance"` or `"blocks of N"` |

Regression and multi-label streams accept `batch_size` in the same way.

### A learner of your own gives the same result on both routes

With `optimise=True` (the default) the library's classifiers, regressors and
anomaly detectors are evaluated by a loop in the Rust core, which calls the
native model and not the Python methods. That loop is used only when it
gives what the Python methods would give. If you subclass a learner and
redefine `predict` or `train` (`score_instance` for an anomaly detector), or
set one of them on the object, the evaluation calls your methods, with
`optimise=True` too. The library's learners keep the fast loop.

```python
import numpy as np

from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
X = rng.normal(size=(5_000, 3))
stream = NumpyStream(X, (X[:, 0] + X[:, 1] > 0).astype(int))


class Cautious(HoeffdingTree):
    """Says class 0 unless the tree gives class 1 at least 0.9."""

    def predict(self, instance):
        votes = self.predict_proba(instance)
        return int(votes is not None and votes.sum() > 0 and votes[1] / votes.sum() >= 0.9)


for optimise in (True, False):
    results = prequential_evaluation(stream, Cautious(stream.get_schema()), optimise=optimise)
    print(f"optimise={optimise}: accuracy {results.cumulative.accuracy():.2f}")
print(f"plain tree: accuracy {prequential_evaluation(stream, HoeffdingTree(stream.get_schema())).cumulative.accuracy():.2f}")
```

<!-- output -->
```text
optimise=True: accuracy 84.72
optimise=False: accuracy 84.72
plain tree: accuracy 95.86
```

Up to version 0.6.0 the first line was the plain tree's accuracy: the
redefined `predict` was ignored. A redefined `predict_proba` alone changes
nothing in either route, because the evaluation calls `predict`.

## Labels that arrive later

In production the label of an instance is often known minutes or days after
the prediction, some labels never arrive, and they do not come in order.
`DelayedLabels` handles that: you tell it about each observation when you
predict, and about each label when you learn it.

```python
import numpy as np

from fugaxml.evaluation import DelayedLabels

stream.restart()
session = DelayedLabels(HoeffdingTree(schema), schema, max_pending=1_000)

rng = np.random.default_rng(0)
waiting = []                                   # (observation id, its true label)
for number in range(20_000):
    instance = stream.next_instance()
    session.predict(number, instance)          # predict now, remember under this id
    if rng.random() < 0.9:                     # one label in ten never arrives
        waiting.append((number, instance.y_index))
    if len(waiting) >= 200:                    # labels come 200 at a time, shuffled
        rng.shuffle(waiting)
        for key, label in waiting:
            session.label(key, label)          # scored with the prediction made back then
        waiting = []

print(f"accuracy {session.evaluator.accuracy():.2f} over {session.labelled} labelled observations")
print(f"waiting {session.pending}, expired {session.expired}, labels ignored {session.unknown}")
```

<!-- output -->
```text
accuracy 86.45 over 18000 labelled observations
waiting 875, expired 1125, labels ignored 0
```

What it guarantees:

- **Identifiers.** Each observation has a key that you choose (an order id, a
  row number, a timestamp). Two observations with identical attribute values
  are two observations: they have different keys and are never confused.
- **Original predictions.** `label(key, y)` scores the prediction that
  `predict(key, ...)` returned at the time, not a new one made with a model
  that has learned since. Learners that watch for drift receive that same
  prediction (`train(instance, prediction=...)`), so their error signal is
  the error that really happened.
- **Any order.** Labels can arrive in any order.
- **Bounded memory.** At most `max_pending` observations wait for a label;
  when there are more, the oldest is dropped. With `max_age=N` an observation
  is also dropped once N later predictions have been made. Dropped
  observations are counted in `expired`.
- **No double counting.** A label for an observation that expired, was never
  predicted or was already labelled is ignored: `label` returns `False` and
  adds one to `unknown`. Nothing is scored or learned twice.
- **Labels are checked first.** A class index must be a whole number within
  the classes of the schema (`1` and `1.0` are accepted, `0.9`, `True` and
  `"1"` are not), a regression target a finite number, a multi-label
  target a vector of 0 and 1 with one position per label. An invalid label
  raises `ValueError` before anything changes: the observation keeps
  waiting, no metric moves, and the corrected label is accepted and learned
  once.

```python
from fugaxml.classifier import NaiveBayes
from fugaxml.core import Instance
from fugaxml.stream import Schema

readings = Schema(["temperature"], ["ok", "fail"])
checked = DelayedLabels(NaiveBayes(readings), readings)
checked.predict("reading-1", Instance.from_array(readings, [71.0]))
for label in (2, 0.9, 1):
    try:
        print(label, "->", checked.label("reading-1", label), "| waiting", checked.pending)
    except ValueError as error:
        print(label, "->", error, "| waiting", checked.pending)
```

<!-- output -->
```text
2 -> a label is a class index from 0 to 1, not 2 | waiting 1
0.9 -> a label is a class index from 0 to 1, not 0.9 | waiting 1
1 -> True | waiting 0
```

- **An error while learning.** If the learner's `train` raises, the error
  reaches you. The observation had a valid label and was already scored: it
  is not put back, because a learner left half trained would learn it
  twice. It counts in `labelled` and in `train_errors`.

- **Delays in time.** Give `predict` and `label` a `timestamp` (numbers, or
  datetimes) and delays are measured in time. `max_delay` drops an
  observation whose label has not come that long after its prediction, and
  ignores a label that comes later than that; `mean_delay` is the average
  wait of the labelled ones.

```python
from datetime import datetime, timedelta

timed = DelayedLabels(HoeffdingTree(schema), schema, max_delay=timedelta(hours=1))
noon = datetime(2026, 3, 1, 12)
rows = [instance for _, instance in zip(range(3), SEA(instance_random_seed=2))]
for minute, row in zip((0, 10, 20), rows):
    timed.predict(minute, row, timestamp=noon + timedelta(minutes=minute))
print(timed.label(10, rows[1].y_index, timestamp=noon + timedelta(minutes=40)))     # 30 minutes later: used
print(timed.label(0, rows[0].y_index, timestamp=noon + timedelta(minutes=75)))      # 75 minutes later: too late
print(timed.mean_delay, timed.pending, timed.expired)
```

<!-- output -->
```text
True
False
0:30:00 1 1
```

| | Default | Meaning |
|---|---|---|
| `DelayedLabels(learner, schema, max_pending, max_age, window_size, max_delay)` | 10,000, `None`, `None`, `None` | `max_pending` and `max_age` must be at least 1; `max_delay` in the units of the timestamps |
| `deduplicate`, `hold_labels` | 0, 0 | how many labelled keys are remembered to recognise repetitions, and how many early labels are kept ([below](#messages-delivered-twice-and-labels-that-come-first)) |
| `save_checkpoint(directory, position=None, owner=None, keep_previous=True)`, `from_checkpoint(directory, learner=None)` | | [stopping and continuing](#stopping-and-continuing-a-session) |
| `predict(key, instance, timestamp=None)` | | returns the prediction; a key that is already waiting raises `ValueError` |
| `label(key, y, timestamp=None)` | | `y`: class index, number (regression) or 0/1 vector (multi-label); returns whether it was used |
| `mean_delay` | | average time between prediction and label; `None` without timestamps |
| `evaluator` | | a `ClassificationEvaluator`, `RegressionEvaluator` or `MultiLabelEvaluator`, by the schema |
| `pending`, `expired`, `unknown`, `labelled`, `train_errors`, `duplicates`, `duplicate_labels`, `held` | | counters |
| `watermark` | | the latest timestamp seen: what the session takes as now |

Memory per waiting observation: one copy of the attribute values (8 bytes
each), the prediction, and the context described below if the learner has
one (for `OnlineThresholds` 8 bytes per label; for `FoundationAutoML` one
prediction per loaded candidate, at most two). The total is at most
`max_pending` times that. All of it is freed when the label arrives or the
observation expires.

### What a learner computed when it predicted

Some learners need at training time something they produced at prediction
time. `OnlineThresholds` counts the probabilities it gave, and
`FoundationAutoML` compares what each candidate predicted. With late labels
or blocks, other predictions happen in between, so asking the learner
again would give the answer of a model that has learned since.

The protocol is optional, two methods:

- `predict_with_context(instance)` returns `(prediction, context)`. The
  context is whatever the learner wants back; nobody else reads it.
- `train(instance, context=...)` receives it with the label.

`DelayedLabels` keeps the context with the observation, under its key, and
`prequential_evaluation` keeps it for each instance of a block. A learner
with only `predict` and `train` works as before. The two learners of the
library that use it:

```python
from fugaxml.multilabel import BinaryRelevance, OnlineThresholds
from fugaxml.stream import MultiLabelNumpyStream

Y = np.stack([X[:, 0] > 0, X[:, 1] > 1.5], axis=1).astype(int)        # the second label is rare
labels = MultiLabelNumpyStream(X, Y)
model = OnlineThresholds(BinaryRelevance(labels.get_schema(), NaiveBayes))
late = DelayedLabels(model, labels.get_schema(), max_pending=500)
waiting = []
for number, instance in enumerate(labels):
    late.predict(number, instance)                                    # the probabilities given now are kept with the observation
    waiting.append((number, instance.y_labels))
    if len(waiting) == 200:                                           # labels come 200 at a time, newest first
        for key, y in reversed(waiting):
            late.label(key, y)
        waiting = []
print("thresholds:", np.round(model.thresholds, 2), "macro F1:", round(late.evaluator.macro_f1(), 1))
```

<!-- output -->
```text
thresholds: [0.49 0.28] macro F1: 94.6
```

To use it in a learner of your own:

```python
class Mine:
    def predict(self, instance):
        return self.predict_with_context(instance)[0]

    def predict_with_context(self, instance):
        scores = self.model.scores(instance.x)        # your own code
        return int(scores.argmax()), scores           # the scores come back with the label

    def train(self, instance, context=None):
        scores = context if context is not None else self.model.scores(instance.x)
        ...
```

If your own loop calls `predict` and `train` directly, pass the context
yourself. Without it these learners use what they compute at the moment of
training, which is right only when the label comes right after the
prediction.

### Three times

An observation has three moments, and the session keeps them apart:

- **When it happened**: the `timestamp` you give to `predict`. Delays are
  measured from it, and `max_delay` counts from it.
- **When it arrived**: the order of the calls to `predict`. `max_pending`
  and `max_age` count arrivals, not time. A reading can arrive after one
  that happened later.
- **When its label was received**: the `timestamp` you give to `label`.
  `mean_delay` is the average of this minus the first. A label received
  more than `max_delay` after its observation happened is ignored.

`watermark` is the latest timestamp seen in either call. Observations
expire when the watermark is more than `max_delay` past their time, so
time moves only when a call brings a later timestamp.

### Messages delivered twice, and labels that come first

Queues and brokers deliver at least once, and readings and labels often
travel separately. Two options, both off by default and both bounded:

```python
session = DelayedLabels(NaiveBayes(readings), readings, deduplicate=1_000, hold_labels=1_000)
reading = Instance.from_array(readings, [71.0])

print(session.label("r-1", 1), "| held:", session.held)               # the label arrives before its reading
print(session.predict("r-1", reading), "| labelled:", session.labelled)   # predicted, then the held label is applied
print(session.predict("r-1", reading), "| duplicates:", session.duplicates)   # delivered again: the first prediction, the model is not asked
print(session.label("r-1", 1), "| duplicate labels:", session.duplicate_labels, "| labelled:", session.labelled)
```

<!-- output -->
```text
False | held: 1
None | labelled: 1
None | duplicates: 1
False | duplicate labels: 1 | labelled: 1
```

(The prediction is `None` because this model had learned nothing when it
was asked; the repetition returns that same first answer.)

- `deduplicate=N` remembers the keys and predictions of the last `N`
  labelled observations. A repeated `predict`, for a key that is waiting
  or remembered, returns the first prediction and does not ask the
  learner. A repeated label is ignored.
- `hold_labels=N` keeps up to `N` labels whose observation has not been
  predicted. When it is, the label is applied right after the prediction.
  Beyond `N` the oldest is dropped (`unknown`).

A repeated label and a repeated pair are different cases. Without
`deduplicate`, a second label for the same key is always ignored, because
the observation is no longer waiting; but a second `predict` and `label`
with the same key, after the first was labelled, is a new observation and
is scored again. With `deduplicate`, both repetitions are recognised
while the key is among the last `N`.

### Stopping and continuing a session

```python
session.predict("r-2", reading)                                       # still waiting when the process stops
session.save_checkpoint("session-state", position={"row": 2})

restored = DelayedLabels.from_checkpoint("session-state")             # in this process or another
print(restored.pending, restored.labelled, restored.position, restored.label("r-2", 0))
```

<!-- output -->
```text
1 1 {'row': 2} True
```

`save_checkpoint(directory, position=...)` writes the learner (a
pipeline with its transforms, detectors and random state included), the
waiting observations with their predictions and contexts, the held
labels, the remembered keys, the metrics, the counters and the clock. A
session restored from it continues exactly as the one that was saved: the
tests compare an uninterrupted run with one stopped twice and finished in
another process, event by event.

- `position` is whatever tells you where your source was: a row number,
  the offsets of a consumer. It comes back as `restored.position`. The
  in-memory streams, `IterableStream` and `CSVChunkStream` have
  `stream.position` and `stream.seek(position)`.
- The checkpoint replaces the previous one in one step, after its files
  are on the disk: a process that dies while saving leaves the previous
  checkpoint usable. The previous one is kept as `directory.old`
  (`keep_previous=False` does without it) and is restored, with a
  warning and the reason in `restored.recovered`, if the newest is
  damaged. `owner` refuses the write of a worker that no longer owns the
  work. All of this, with `fugaxml.checkpoints.verify`, is in
  [Checkpoints that survive failures](examples/checkpoints.md).
- The learner is saved with its own `save_checkpoint(path)` if it has one,
  else it is pickled. A learner that needs more than a file to come back
  (a foundation learner needs its model, `FoundationAutoML` its
  candidates) is restored by you from `directory/learner.ckpt` and passed
  as `from_checkpoint(directory, learner=...)`.
- A checkpoint written by a newer format, or one that is not a session,
  raises before anything is restored.
- **Trust.** `session.pkl` and a pickled `learner.ckpt` are pickle files:
  loading them runs code. Restore only checkpoints that you wrote, from a
  place others cannot write to. The models of the Rust core inside them
  are in their own checked format, but the file around them is not.
- A session whose learner can be pickled can also be pickled whole.

A complete worker on top of this, with two Kafka topics, is in
[Readings and labels from Kafka](streaming-kafka.md).

### Labels of one observation at different times

With a multi-label schema, `label(key, y)` takes -1 for the labels that
are not known yet. The known ones are scored and learned at once, each
once; the observation waits for the others and `label` returns `True`
when the last one arrives (`partial_labels` counts the deliveries before
that). The learner must learn from partial targets: `BinaryRelevance`
does, alone, inside `OnlineThresholds` or behind a `Pipeline`; with
another learner a partial label raises before anything changes. An
example is in
[Probabilities, failure types with their own delay, and intervals](examples/probabilities-and-intervals.md#each-failure-type-when-it-is-confirmed).

### Observations without labels and drift

A drift signal that needs no label can move as soon as an observation is
seen. `DriftAwareFoundationLearner` with `signal="embedding"` or
`"confidence"` has `observe(instance)`: it predicts and feeds the detector at
once. `DelayedLabels` calls it for you, and when the label arrives the learner
is told that the observation was already counted (`observed=True`), so the
detector does not see it twice. With `signal="error"` nothing can be known
before the label, and the detector is fed when it arrives, with the original
prediction. See [foundation models](foundation.md#drift-aware-adaptation).

### Watching a session

`DelayedLabels(on_metric=...)` reports latencies, label delay, expirations,
drift and checkpoints to a function of yours as they happen:
[Watching a model in production](examples/monitoring.md).

## Metrics of probabilities

`ClassificationEvaluator` scores the classes predicted. Its `roc_auc` is
that of those classes, (sensitivity + specificity) / 2. To score the
probabilities use `ProbabilisticEvaluator` (cumulative, fixed memory) or
`ProbabilisticWindowedEvaluator` (the last `window_size` instances,
exact): `update(y, proba)` with what `predict_proba` returned, then
`roc_auc`, `pr_auc` (average precision), `brier`, `log_loss`, `ece` and
`calibration()`. They are for a binary target; `positive=` chooses the
class. The cumulative areas are those of the probabilities rounded to
1/`bins` (1,000 by default). Guide and example:
[Probabilities, failure types with their own delay, and intervals](examples/probabilities-and-intervals.md).

For a multi-label learner, `MultiLabelProbabilisticEvaluator` keeps those
metrics for each label and gives their mean over the labels
(`macro_roc_auc`, `macro_pr_auc`, `macro_brier`, `macro_log_loss`,
`macro_ece`); `per_label()` is the table behind them. A label that is not
known (-1) is left out of its own counts, and a label that has had no
positive has no area and is left out of that mean. Example:
[step 7 of the PyTorch guide](examples/deep-learning.md).

## Forgetting and plasticity

When a stream is a sequence of tasks, score the learner on a test set of
every task after each one and give the matrix to
`continual_metrics(accuracy, baseline=None, reference=None)`:
`accuracy[i][j]` is the score on task `j` after learning tasks `0..i`. It
returns `average_accuracy`, `backward_transfer` (negative is forgetting),
`forgetting`, and `learning_accuracy`, the score on each task right after
learning it, which measures plasticity; with `baseline` (the scores of
the untrained model) also `forward_transfer`, and with `reference` (the
scores of a model trained on the tasks together) `intransigence`. The
definitions and their papers are in the function's documentation.
Example: [step 11 of the PyTorch guide](examples/deep-learning.md).

## Memory of the anomaly evaluators

`AnomalyDetectionWindowedEvaluator(schema, window_size)` keeps the last
`window_size` labels and scores and nothing older, whatever the length of
the stream. Every `window_size` instances it adds one row (instances, AUC)
to `result_windows`; `max_windows=n` keeps only the last `n` rows.

`AnomalyDetectionEvaluator` reports the AUC of the whole stream, which is
exact and therefore needs every label and score: 9 bytes per instance. Use
the windowed evaluator when the stream has no end.

```python
from fugaxml.evaluation import AnomalyDetectionWindowedEvaluator

evaluator = AnomalyDetectionWindowedEvaluator(readings, window_size=1_000, max_windows=10)
scores = rng.normal(size=100_000)
truth = (scores + rng.normal(size=100_000) > 2).astype(int)
for y, score in zip(truth, scores):
    evaluator.update(int(y), float(score))
print(len(evaluator.result_windows), "rows of metrics, last AUC", round(evaluator.auc()[-1], 3))
```

<!-- output -->
```text
10 rows of metrics, last AUC 0.881
```

## Common mistakes

- Comparing a per-instance score with a block score. The block score is
  lower for the same model (above: by the labels of up to 499 instances).
- Using `batch_size` to make a slow model faster and then reporting the
  number as if it were per instance. Report the protocol.
- Reusing a key in `DelayedLabels` while the first observation is still
  waiting. It raises, on purpose.
- Expecting expired labels to be learned. They are dropped: raise
  `max_pending` if your labels are slower than that.

## Tests

`python/tests/test_evaluation_protocols.py`: a block is predicted before any
of its labels is learned (with and without `predict_batch`), the protocol is
named, out-of-order labels, identical rows, expiry by count and by age,
unknown and repeated labels, regression, timestamps (expiry by time,
late labels, datetimes). Run them with
`pytest python/tests/test_evaluation_protocols.py`.

`python/tests/test_probabilistic_metrics.py`: the metrics of
probabilities against scikit-learn, exactly on the grid and in a window;
unknown labels left out of counts and of learning; the labels of an
observation arriving in parts, twice, before the observation and after
its expiry; selection by Hamming loss, macro-F1 and cost; the width of an
interval as the quantile it should be, its adaptation after a change, and
late labels.

`python/tests/test_recoverable_session.py`: an uninterrupted run against
one stopped after 137 and after 500 events and finished in another process
(a pipeline with an adaptive random forest, multi-label thresholds, and a
model selection whose incumbent changes), compared by event id with
metrics, counters and selection history; pickle; a checkpoint that fails
to save leaves the previous one; repeated labels and repeated pairs;
early labels; the three times; positions of the streams.

`python/tests/test_evaluation_reliability.py`: a redefined method gives the
same result on both routes (classification, regression, anomaly detection,
per instance and in blocks) and the library's learners keep the fast loop;
invalid labels of each kind change nothing and can be corrected; thresholds
count the original probabilities with labels in either order, after an
expiry and in blocks with a shorter last block; a candidate of
`FoundationAutoML` is never scored on a prediction it did not make, also
when the incumbent changes with observations waiting; the windowed anomaly
evaluator keeps at most its window over 100,000 instances and each of its
100 AUC values equals a reference computed on the last window.

## Limits

- Block evaluation runs in Python even for models with a fast path.
- On the fast path the stream is in memory and evaluated in one call to
  the core: `on_window` receives the rows when that call returns, not
  while it runs.
- With `max_delay` every `predict` and `label` needs a timestamp. Old
  observations are dropped as time advances in the calls: nothing happens
  between calls.
- The anomaly and clustering evaluators have no block or delayed mode.
- A learner with `observe` (the drift-aware foundation learner) is asked
  through `observe`, which has no context.
- A checkpoint is read by the version that wrote it and later ones; the
  format number is checked, the content of a pickled learner is not.
- The exact AUC of a whole stream needs memory that grows with it; there is
  no approximate one.
