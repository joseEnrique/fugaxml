# Sensors at different rates

A window of sensor data often holds several variables, and not all at the
same rate: an accelerometer at 100 values per second next to a heart rate
at 10. A foundation model for time series reads each as a series; the
learner puts them together. This page needs the PyTorch backend
(`pip install 'fugaxml[foundation]'`) and downloads a model of about 110 MB the
first time, so its model blocks are not run with the other examples; their
output is from a run on CPU.

## The data

Two sensors over the same 48 steps. The second one reports every other
step, so it has 24 values. The class is whether the two move together,
which neither sensor shows alone.

```python
import numpy as np

from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
t = np.arange(48)
first = np.sin(t / 4 + rng.uniform(0, 6, (600, 1))) + rng.normal(0, 0.1, (600, 48))
y = rng.integers(0, 2, 600)
second = (np.where(y[:, None] == 1, first, -first) + rng.normal(0, 0.1, (600, 48)))[:, ::2]
X = np.hstack([first, second])             # an instance: the 48 values of one sensor, then the 24 of the other
schema = NumpyStream(X, y).get_schema()
print(X.shape, "classes:", np.bincount(y))
```

<!-- output -->
```text
(600, 72) classes: [317 283]
```

## One embedding per variable

`variates` tells the model how the instance is split: a number of
variables of the same length, or the length of each.

<!-- skip -->
```python
from fugaxml.foundation import FoundationModel


def load():
    return FoundationModel.from_pretrained("autogluon/chronos-2-small", backend="torch")


print(load().embed(X[:3], variates=[48, 24]).shape)     # two embeddings of 512 numbers side by side
```

```text
(3, 1024)
```

## Learners

Each variable can go through the model on its own (any model), or the
variables can be encoded jointly (`joint=True`, Chronos-2 and Chronos-3),
so that they attend to each other. Jointly, the slower sensor is repeated
up to the rate of the faster one, which is what is usually done.

<!-- skip -->
```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import LoRA, OnlineAdapterLearner, OnlineTransferLearner

for name, learner in {
    "frozen, each sensor on its own": OnlineTransferLearner(schema, load(), HoeffdingTree, variates=[48, 24]),
    "frozen, encoded jointly": OnlineTransferLearner(schema, load(), HoeffdingTree, variates=[48, 24], joint=True),
    "LoRA, encoded jointly": OnlineAdapterLearner(schema, load(), adapter=LoRA(rank=4), variates=[48, 24], joint=True),
    "LoRA in the mixing layers too": OnlineAdapterLearner(schema, load(), adapter=LoRA(rank=4, mixing_layers=True), variates=[48, 24], joint=True),
}.items():
    print(f"{name:32s} {prequential_evaluation(NumpyStream(X, y), learner).cumulative.accuracy():.1f}")
```

```text
frozen, each sensor on its own   59.2
frozen, encoded jointly          98.8
LoRA, encoded jointly            91.7
LoRA in the mixing layers too    91.8
```

- `OnlineTransferLearner` keeps the model frozen and trains a classifier
  of the library on its embeddings.
- `OnlineAdapterLearner` also trains small adapters inside the model
  (LoRA) as the stream arrives. `LoRA(mixing_layers=True)` puts adapters
  in the layers where the variables attend to each other as well.
- Here the class is in how the sensors relate, so encoding them jointly
  is what finds it. When each variable carries the class by itself, each
  on its own is as good and works with every model.
- On these 600 instances the frozen model with a tree is ahead of the
  adapted one.

More in [several variables per window](../foundation.md#several-variables-per-window)
and its [report](../reports/2026-12-11-foundation-variates.md).
