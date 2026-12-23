# Watching a model in production

A model that learns from a stream has to be watched while it runs: how
long it takes, how many labels come back and how late, whether it has
detected a change. `DelayedLabels` tells a function of yours as things
happen.

## 1. A function that receives the events

`on_metric(name, value)` is called with a name and a number. If it
raises, the session goes on: the error is counted in
`session.metric_errors` and the first one is shown as a warning. Here it
keeps totals in a dictionary.

```python
from collections import defaultdict

import numpy as np

from fugaxml.classifier import AdaptiveRandomForestClassifier
from fugaxml.core import Instance
from fugaxml.evaluation import DelayedLabels
from fugaxml.stream import Schema

totals, calls = defaultdict(float), defaultdict(int)


def on_metric(name, value):
    totals[name] += value
    calls[name] += 1


rng = np.random.default_rng(0)
X = rng.normal(size=(4000, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
y[2000:] = 1 - y[2000:]                         # the concept changes half way

schema = Schema(["a", "b", "c", "d"], ["ok", "fail"])
learner = AdaptiveRandomForestClassifier(schema, ensemble_size=10, random_seed=1)
session = DelayedLabels(learner, schema, max_pending=50, on_metric=on_metric)

for i in range(4000):
    session.predict(f"reading-{i}", Instance.from_array(schema, X[i]), timestamp=float(i))
    if i >= 20 and (i - 20) % 10:               # labels come 20 readings later; one in ten never comes
        session.label(f"reading-{i - 20}", int(y[i - 20]), timestamp=float(i))

for name in ("predictions", "labelled", "expired", "drifts"):
    print(f"{name}: {totals[name]:.0f}")
print("mean label delay:", totals["label_delay"] / calls["label_delay"])
```

<!-- output -->
```text
predictions: 4000
labelled: 3582
expired: 369
drifts: 10
mean label delay: 20.0
```

The counts are how many events happened since the previous call, so
adding them gives the total. `drifts` comes from the learner: each tree
of the forest that replaced itself after the change.

## 2. Times

`predict_seconds` and `train_seconds` are reported once per call, so you
can keep the distribution and not only the mean.

```python
print("predictions timed:", calls["predict_seconds"], "- trainings timed:", calls["train_seconds"])
print("the mean prediction took under a millisecond:", totals["predict_seconds"] / calls["predict_seconds"] < 1e-3)
```

<!-- output -->
```text
predictions timed: 4000 - trainings timed: 3582
the mean prediction took under a millisecond: True
```

## 3. Levels, when you want them

What is waiting now is not an event. `gauges()` computes it when asked:

```python
for name, value in session.gauges().items():
    print(name, round(value, 3))
```

<!-- output -->
```text
pending 49
held 0
pending_bytes 1568
label_coverage 0.895
mean_delay_seconds 20.0
model_bytes 226472
```

`label_coverage` is the share of the predictions made that have been
labelled. `pending_bytes` is the memory of the attribute values that
wait; `model_bytes` is given when the learner says its size.

## 4. Checkpoints

Saving and restoring are reported too. The function is not saved with the
session: give it again when restoring. The restored session reports only
what happens from then on.

```python
session.save_checkpoint("state")
print("checkpoint reported:", calls["checkpoint_seconds"], "- size over 10 kB:", totals["checkpoint_bytes"] > 10_000)

resumed = DelayedLabels.from_checkpoint("state", on_metric=on_metric)
print("restore reported:", calls["restore_seconds"], "- predictions so far:", f"{totals['predictions']:.0f}")
```

<!-- output -->
```text
checkpoint reported: 1 - size over 10 kB: True
restore reported: 1 - predictions so far: 4000
```

## 5. Prometheus

`python/examples/prometheus_metrics.py` turns these calls into
Prometheus counters and histograms and serves them
(`pip install prometheus-client`; FugaxML does not need it):

<!-- skip -->
```python
from prometheus_metrics import exporter

on_metric, watch, registry = exporter(labels={"partition": "3"})
session = DelayedLabels(learner, schema, on_metric=on_metric)
watch(session)                                   # exports gauges() at every scrape
```

The rate of `fugaxml_predictions_total` is the throughput, and the
resident memory of the process is exported by the Prometheus client
itself on Linux.

## The names

| Name | Value |
|---|---|
| `predictions`, `labelled`, `expired`, `unknown_labels`, `duplicates`, `duplicate_labels`, `partial_labels`, `train_errors` | events since the previous call |
| `drifts`, `model_changes` | what the learner reports: the `drifts` and `switches` of its `telemetry`, or the drift count of a native ensemble |
| `predict_seconds`, `train_seconds` | seconds of one call to the learner |
| `label_delay` | what one labelled observation waited (seconds, or the unit of your timestamps) |
| `checkpoint_seconds`, `checkpoint_bytes`, `restore_seconds` | one save or restore |

## Limits

- Never put the key of an observation in the name of a metric or in a
  label: a monitoring system keeps one series per distinct value. The
  callback receives no key for that reason.
- A learner that reports neither `telemetry` nor a drift count gives no
  `drifts`: a single Hoeffding tree, for example.
- With a callback each observation costs about 5 microseconds more
  (measured with Naive Bayes: 5.5 without, 10.3 with); without one,
  nothing.
- An exception raised by the callback stops the call that reported.
