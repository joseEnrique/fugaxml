# Probabilities, failure types with their own delay, and intervals

How good are the probabilities a model gives, not only its classes; how to
learn each failure type as soon as it is confirmed; how to choose between
multi-label models by what matters to you; and how to put an interval
around the prediction of any regressor.

## How good are the probabilities

One machine in twenty is about to fail. A model that always answers "fine"
is right 95 % of the time, so accuracy says little. What matters is whether
the machines about to fail get the higher probabilities.

```python
import numpy as np

from fugaxml.classifier import HoeffdingTree
from fugaxml.core import LabeledInstance
from fugaxml.evaluation import ClassificationEvaluator, ProbabilisticEvaluator, ProbabilisticWindowedEvaluator
from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
n = 20_000
X = rng.normal(size=(n, 4))
wear = X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.7, n)
fails = (wear > np.quantile(wear, 0.95)).astype(int)
schema = NumpyStream(X, fails).get_schema()

learner = HoeffdingTree(schema)
classes = ClassificationEvaluator(schema=schema)
probabilities = ProbabilisticEvaluator()                        # everything since the start, fixed memory
recent = ProbabilisticWindowedEvaluator(window_size=2_000)      # the last 2,000 instances, exact
for x, y in zip(X, fails):
    instance = LabeledInstance(schema, x, int(y))
    proba = learner.predict_proba(instance)                     # before learning from it
    classes.update(int(y), learner.predict(instance))
    probabilities.update(y, proba)
    recent.update(y, proba)
    learner.train(instance)

print(f"accuracy {classes.accuracy():.1f} %, AUC of the classes predicted {classes.roc_auc():.3f}")
print({name: round(value, 3) for name, value in probabilities.metrics_dict().items()})
print({name: round(value, 3) for name, value in recent.metrics_dict().items()})
```

<!-- output -->
```text
accuracy 95.9 %, AUC of the classes predicted 0.662
{'instances': 20000.0, 'roc_auc': 0.919, 'pr_auc': 0.542, 'brier': 0.031, 'log_loss': 0.177, 'ece': 0.007}
{'instances': 20000.0, 'roc_auc': 0.931, 'pr_auc': 0.58, 'brier': 0.034, 'log_loss': 0.152, 'ece': 0.015}
```

- `roc_auc`: how often a machine about to fail gets a higher probability
  than one that is not. The `roc_auc` of `ClassificationEvaluator` is a
  different number: it looks only at the classes predicted, one threshold,
  and a model that seldom says "fails" scores low there however well it
  ranks.
- `pr_auc` (average precision): the one to follow when failures are rare.
  A model that knows nothing gets the fraction of positives, here 0.05.
- `brier`, `log_loss`: lower is better; they punish being sure and wrong.
- `ece`: how far, on average, the probabilities are from what then
  happens. The table behind it:

```python
print(probabilities.calibration().round(3).to_string(index=False))
```

<!-- output -->
```text
 mean_probability  fraction_positive  instances
            0.010              0.013    17949.0
            0.142              0.164      634.0
            0.259              0.325      406.0
            0.325              0.332      382.0
            0.448              0.500      146.0
            0.553              0.523       88.0
            0.651              0.606      132.0
            0.748              0.703       74.0
            0.847              0.754       61.0
            0.969              0.836      128.0
```

When the model says about 0.65, the `fraction_positive` column says how
often the machine did fail.

## Each failure type when it is confirmed

A bearing failure is confirmed within the hour, a leak a week later. A
multi-label target can be given in parts: -1 is "not known yet".

```python
from fugaxml.core import Instance
from fugaxml.evaluation import DelayedLabels
from fugaxml.multilabel import BinaryRelevance
from fugaxml.stream import MultiLabelSchema

failures = MultiLabelSchema(["vibration", "humidity"], ["bearing", "leak"])
session = DelayedLabels(BinaryRelevance(failures, HoeffdingTree), failures)

session.predict("m7-0931", Instance.from_array(failures, [2.1, 0.3]))
print(session.label("m7-0931", [1, -1]), "| waiting:", session.pending, "| partial:", session.partial_labels)   # the bearing, now
print(session.label("m7-0931", [-1, 0]), "| waiting:", session.pending, "| labelled:", session.labelled)        # the leak, a week later
```

<!-- output -->
```text
False | waiting: 1 | partial: 1
True | waiting: 0 | labelled: 1
```

The first call scores and teaches the bearing classifier at once; the
observation keeps waiting for the rest. `label` returns `True` when the
last label arrives. A label given twice is not counted twice.
`BinaryRelevance` learns from partial targets (alone, inside
`OnlineThresholds` or behind a `Pipeline`); a classifier chain cannot, and
says so. The evaluators leave unknown labels out of every count.

## Choosing a multi-label model by what matters

By default `FoundationAutoML` compares multi-label candidates by Hamming
loss, where a rare failure hardly weighs. `metric="macro_f1"` gives every
failure type the same weight, and a function gives your own costs:

```python
from fugaxml.core import MultiLabelInstance
from fugaxml.foundation.automl import FoundationAutoML
from fugaxml.multilabel import OnlineThresholds

rng = np.random.default_rng(1)
X2 = rng.normal(size=(6_000, 2))
Y2 = np.stack([X2[:, 0] > 0.8, X2[:, 1] + rng.normal(0, 0.5, 6_000) > 2.2], axis=1).astype(int)   # a frequent failure and a rare one


def a_miss_costs_20(y_true, y_pred):                             # a module-level function, so checkpoints can save it
    known = y_true >= 0
    return float((20 * ((y_true == 1) & (y_pred == 0)) + ((y_true == 0) & (y_pred == 1)))[known].sum())


for metric in (None, "macro_f1", a_miss_costs_20):
    automl = FoundationAutoML(failures, {
        "thresholds at 0.5": lambda: BinaryRelevance(failures, HoeffdingTree),
        "learned thresholds": lambda: OnlineThresholds(BinaryRelevance(failures, HoeffdingTree)),
    }, grace_period=2_000, warm_start=1_000, metric=metric)
    for x, y in zip(X2, Y2):
        instance = MultiLabelInstance(failures, x, y)
        automl.predict(instance)
        automl.train(instance)
    name = getattr(metric, "__name__", metric or "hamming")
    print(f"{name:>16}: {automl.incumbent:<18} scores", {h["candidate"]: round(h["score"], 3) for h in automl.history})
```

<!-- output -->
```text
         hamming: thresholds at 0.5  scores {'thresholds at 0.5': -0.016, 'learned thresholds': -0.03}
        macro_f1: thresholds at 0.5  scores {'thresholds at 0.5': 0.751, 'learned thresholds': 0.712}
 a_miss_costs_20: learned thresholds scores {'thresholds at 0.5': -0.544, 'learned thresholds': -0.345}
```

The scores are in the units of each metric: minus the Hamming loss, the
macro-F1 between 0 and 1, minus the mean cost.

## An interval around a regressor

`AdaptiveInterval` wraps any regressor. The interval is the prediction
plus and minus what covered 90 % of its recent errors, and it widens by
itself when targets start to fall outside.

```python
from fugaxml.core import RegressionInstance
from fugaxml.regressor import AdaptiveInterval, FIMTDD

rng = np.random.default_rng(2)
X3 = rng.random((8_000, 3))
noise = np.where(np.arange(8_000) < 4_000, 0.5, 2.0)             # the process becomes four times noisier half way
y3 = 10 * X3[:, 0] + 5 * X3[:, 1] ** 2 + rng.normal(0, noise)
numeric = NumpyStream(X3, y3, target_type="numeric").get_schema()

model = AdaptiveInterval(FIMTDD(numeric), coverage=0.9)
inside, width = [], []
for x, y in zip(X3, y3):
    low, high = model.predict_interval(Instance.from_array(numeric, x))
    inside.append(low <= y <= high)
    width.append(high - low)
    model.train(RegressionInstance(numeric, x, float(y)))

for name, part in (("before the change", slice(1_000, 4_000)), ("the 300 after it", slice(4_000, 4_300)), ("the rest", slice(4_300, 8_000))):
    print(f"{name:>18}: {np.mean(inside[part]):.1%} inside, mean width {np.mean(width[part]):.2f}")
```

<!-- output -->
```text
 before the change: 89.6% inside, mean width 2.70
  the 300 after it: 85.3% inside, mean width 6.04
          the rest: 90.3% inside, mean width 6.91
```

With late labels, give the wrapped model to `DelayedLabels`: each interval
is then judged as it was given, not as it would be given now.

## What to remember

- Probabilities need their own evaluator; a good accuracy and a poor
  ranking can go together.
- The cumulative evaluator rounds probabilities to a thousandth to keep
  memory fixed; the windowed one is exact and costs its window.
- These metrics are for two classes. With more, they describe `positive`
  against the rest.
- The interval promises its coverage on average over time, not for each
  prediction, and right after an abrupt change it needs some instances to
  catch up.

Measurements: [report](../reports/2026-12-22-probabilistic-metrics.md).
