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
| `results.protocol` | | `"instance"` or `"blocks of N"` |

Regression and multi-label streams accept `batch_size` in the same way.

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
| `predict(key, instance, timestamp=None)` | | returns the prediction; a key that is already waiting raises `ValueError` |
| `label(key, y, timestamp=None)` | | `y`: class index, number (regression) or 0/1 vector (multi-label); returns whether it was used |
| `mean_delay` | | average time between prediction and label; `None` without timestamps |
| `evaluator` | | a `ClassificationEvaluator`, `RegressionEvaluator` or `MultiLabelEvaluator`, by the schema |
| `pending`, `expired`, `unknown`, `labelled` | | counters |

Memory: one copy of the attribute values and the prediction per waiting
observation, so `max_pending` times the size of an instance.

### Observations without labels and drift

A drift signal that needs no label can move as soon as an observation is
seen. `DriftAwareFoundationLearner` with `signal="embedding"` or
`"confidence"` has `observe(instance)`: it predicts and feeds the detector at
once. `DelayedLabels` calls it for you, and when the label arrives the learner
is told that the observation was already counted (`observed=True`), so the
detector does not see it twice. With `signal="error"` nothing can be known
before the label, and the detector is fed when it arrives, with the original
prediction. See [foundation models](foundation.md#drift-aware-adaptation).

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

## Limits

- Block evaluation runs in Python even for models with a fast path.
- With `max_delay` every `predict` and `label` needs a timestamp. Old
  observations are dropped as time advances in the calls: nothing happens
  between calls.
- The anomaly and clustering evaluators have no block or delayed mode.
