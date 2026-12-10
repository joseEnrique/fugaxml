# Tabular foundation models on a stream

TabPFN and TabICL are pretrained models for tables. They are not trained on
your data: they read a set of labelled rows, the context, together with the
rows to predict, and answer in one pass. On a stream, learning is therefore
choosing which labelled rows are in the context. `OnlineInContextLearner`
does that.

They are a different kind of model from the time-series encoders of the
[foundation guide](foundation.md): there is no embedding, no head and no
adapter here.

## What you need

```bash
pip install "fugaxml[tabular]"    # fugaxml and tabicl
```

TabICL is BSD-3 and downloads its weights by itself the first time. A GPU is
not required but makes a large difference (see [Cost](#cost)). For TabPFN see
[TabPFN](#tabpfn) below.

## Step by step

### 1. Create the learner

Give it the schema of the stream, the model, and how many labelled instances
the context holds:

```python
from tabicl import TabICLClassifier

from fugaxml.foundation import OnlineInContextLearner
from fugaxml.stream.generator import SEA

stream = SEA()
learner = OnlineInContextLearner(
    stream.get_schema(),
    TabICLClassifier(),      # add device="cuda" to use a GPU
    context_size=500,        # labelled instances kept; the newest ones by default
)
```

### 2. Predict, then learn, as with any other model

```python
correct = 0
for n, instance in enumerate(stream, start=1):
    correct += learner.predict(instance) == instance.y_index
    learner.train(instance)          # stores the instance in the context
    if n == 200:
        break

print(f"accuracy {correct / n:.2f}")
print(learner.telemetry)
```

`train` costs nothing: it only stores the instance. The model is given the
context again at a prediction after `refit_every` new instances (32 by
default), so its labels are at most 32 instances old.

### 3. Predict in blocks when you can

One call for many rows is far cheaper than one call per row. If your rows
arrive in batches, or you can wait for a few:

```python
import numpy as np

rows = np.array([instance.x for instance in [stream.next_instance() for _ in range(64)]])
classes = learner.predict_batch(rows)            # one class index per row
probabilities = learner.predict_proba_batch(rows)  # one column per class of the schema
```

### 4. Choose what the context keeps

| Your stream | Context | How |
|---|---|---|
| Changes over time (the usual case) | The newest instances | the default |
| Stationary, and you want to cover all of it | A uniform sample of everything seen | `context=ReservoirReplay(1000)` |
| Rare classes that the newest instances may not contain | The same number per class | `context=ClassBalancedReplay(1000)` |

```python
from fugaxml.foundation.replay import ClassBalancedReplay

learner = OnlineInContextLearner(stream.get_schema(), TabICLClassifier(), context=ClassBalancedReplay(500))
```

### 5. Optionally, react to drift

With a drift detector, a detection empties the context except for the newest
`keep_on_drift` instances, so labels of the old concept stop being used at
once instead of leaving one by one:

```python
from fugaxml.drift.detectors import ADWIN

learner = OnlineInContextLearner(
    stream.get_schema(), TabICLClassifier(),
    context_size=500, detector=ADWIN(), keep_on_drift=64,
)
```

`learner.events` lists the detections. With a context of the newest
instances this made little difference in our measurements; it matters with a
reservoir, which otherwise never forgets.

The detector also works for regression (`TabICLRegressor`,
`TabPFNRegressor`). There it is given the absolute error of each prediction
divided by the standard deviation of the targets seen **before** that
instance, so the scale is causal: it never uses the instance's own target
or later ones. Until two different targets have been seen there is no scale
and the detector is given nothing.

Measured with both regressors on 8,000 instances
([report](reports/2026-12-10-foundation-tabular.md#regression)): on a
stream whose target function changes abruptly, the detector halved the
error of the 500 instances after the change (TabICL: mean absolute error
3.03 without it, 1.48 with it). On California housing, where nothing is
known to change, it fired 18 times and made the error 2 to 6 % worse. Use
it when you expect the relation between inputs and target to change.

### 6. Evaluate in blocks, save and resume

The public evaluator runs the block protocol of step 3 for you, and names
it in the result:

```python
from fugaxml.evaluation import prequential_evaluation

results = prequential_evaluation(stream, learner, batch_size=32)   # predicts each block of 32 before learning it
print(results.protocol, results.cumulative.accuracy())
```

`learner.save_checkpoint("context.pkl")` saves the context, the detector
and the counters, and `OnlineInContextLearner.from_checkpoint("context.pkl",
TabICLClassifier())` continues from there with a new estimator of the same
kind ([checkpoints](foundation-checkpoints.md#the-in-context-learner)).
Labels that arrive late go through
[`DelayedLabels`](evaluation-protocols.md#labels-that-arrive-later).

## TabPFN

`TabPFNClassifier` works in the same way. Two things to know, as of
tabpfn 10.3:

- Its current weights need a one-time licence acceptance with an account at
  Prior Labs and a `TABPFN_TOKEN`; the package explains the steps when you
  first call `fit`. The version 2 weights download without that step and are
  the ones we measured:

  ```python
  from tabpfn import TabPFNClassifier
  from tabpfn.constants import ModelVersion

  model = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
  learner = OnlineInContextLearner(stream.get_schema(), model, context_size=500)
  ```

- It did not import with scikit-learn 1.10; `pip install tabpfn "scikit-learn<1.10"`.

Any other object with `fit(X, y)` and `predict_proba(X)` (or `predict(X)` for
regression, as `TabICLRegressor` and `TabPFNRegressor`) works too.

## Cost

These models are accurate and slow. Each `fit` and each prediction call is a
pass through a transformer, against microseconds for a Hoeffding tree.
Measured on an RTX 4060 with a context of 1,000 and blocks of 32:

| | Seconds for 10,000 instances |
|---|---|
| Adaptive Random Forest, 10 trees (CPU) | 0.1 to 0.5 |
| TabPFN v2 | 79 to 217 |
| TabICL | 202 to 380 |

To spend less: a smaller context (250 was as accurate as 1,000 on two
streams of three), a larger `refit_every`, predicting in blocks, and
`TabICLClassifier(n_estimators=1)`.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| Every prediction takes a fraction of a second | One model call per instance | `predict_batch`, a smaller context, a GPU |
| The first predictions are all the same class | The context has one class so far; the model is not called until it has two | Nothing; it passes after a few instances |
| A probability column is always 0 | That class is not in the context | `ClassBalancedReplay`, or a larger context |
| `TabPFNLicenseError` | The current TabPFN weights need a licence acceptance | Follow its message, or use the version 2 weights as above |
| `ImportError` in `tabpfn` mentioning scikit-learn | tabpfn 10.3 with scikit-learn 1.10 | `pip install "scikit-learn<1.10"` |
| Accuracy drops after a change and recovers slowly | Old labels are still in the context | A smaller context, or a `detector` |

## What we measured

10,000 instances of three streams, a context of 1,000 unless said otherwise;
accuracy in percent ([report](reports/2026-12-10-foundation-tabular.md)):

| | Electricity | Covertype | SEA with a drift |
|---|---|---|---|
| Hoeffding Tree | 85.6 | 60.2 | 85.3 |
| Adaptive Random Forest, 10 trees | 91.3 | 80.2 | 86.8 |
| TabICL, newest 1,000 | 86.3 | 83.4 | 88.9 |
| TabICL, newest 250 | 85.8 | 84.5 | 87.4 |
| TabPFN v2, newest 1,000 | 87.0 | 83.4 | 88.8 |

In context, both models beat an Adaptive Random Forest on two streams of
three and lose clearly on Electricity, at a few hundred to a few thousand
times the computing time.

## Limits

- Nominal attributes are passed as their numeric codes; tell the model which
  columns are categorical through its own options.
- A checkpoint does not hold the model: you pass a new estimator, and
  predictions continue exactly only if its `fit` is deterministic.
- One run per configuration: the streams are fixed and the models were used
  with their default settings.
