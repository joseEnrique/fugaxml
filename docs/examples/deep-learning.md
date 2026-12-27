# A PyTorch network that learns from a stream

`fugaxml.deep.TorchLearner` wraps a `torch.nn.Module` of your own so that
it predicts and learns one instance at a time, like the other learners.
PyTorch is not installed by FugaxML: `pip install torch`.

## 1. Wrap a module

The module receives a float tensor `(batch, features)` and returns one
output per class.

```python
import numpy as np
import torch

from fugaxml.deep import TorchLearner
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
X = rng.normal(size=(3000, 8))
y = (X[:, 0] * X[:, 1] > 0).astype(int)        # not separable by a line

torch.manual_seed(0)                            # the first weights
module = torch.nn.Sequential(torch.nn.Linear(8, 24), torch.nn.ReLU(), torch.nn.Linear(24, 2))
stream = NumpyStream(X, y)
learner = TorchLearner(stream.get_schema(), module)
results = prequential_evaluation(stream, learner, window_size=1000)
print("accuracy by window:", [round(a, 1) for a in results.windowed.accuracy()])
```

<!-- output -->
```text
accuracy by window: [50.3, 55.3, 58.4]
```

Each instance is predicted first and learned afterwards, as with any
other learner.
It learns slowly here: the default optimiser (Adam with a learning
rate of 0.001) is a cautious one. Step 3 changes it.

## 2. When the weights move

`train` stores the instance. Every `update_every` instances (16 unless
changed) one optimisation step runs on them: a micro-batch. `predict`
never changes the weights. `flush()` runs the step now on what is waiting,
for the end of a stream.

```python
print("steps:", learner.telemetry["updates"], "waiting:", len(learner._pending))
learner.flush()
print("steps:", learner.telemetry["updates"], "waiting:", len(learner._pending))
```

<!-- output -->
```text
steps: 187 waiting: 8
steps: 188 waiting: 0
```

## 3. Your optimiser, your loss, replay

`optimizer` is a function from the parameters to an optimiser and `loss` a
function of `(outputs, targets)`. A replay buffer adds older instances to
every step, which helps a network not to forget.

```python
from functools import partial

from fugaxml.foundation.replay import ReservoirReplay

torch.manual_seed(0)
module = torch.nn.Sequential(torch.nn.Linear(8, 24), torch.nn.ReLU(), torch.nn.Linear(24, 2))
stream = NumpyStream(X, y)
learner = TorchLearner(
    stream.get_schema(), module,
    optimizer=partial(torch.optim.Adam, lr=0.01),
    loss=partial(torch.nn.functional.cross_entropy, label_smoothing=0.05),
    replay=ReservoirReplay(512), replay_ratio=1.0,   # one replayed instance per new one
    gradient_clip=1.0,
)
results = prequential_evaluation(stream, learner, window_size=1000)
print("accuracy by window:", [round(a, 1) for a in results.windowed.accuracy()])
```

<!-- output -->
```text
accuracy by window: [63.9, 91.7, 95.9]
```

## 4. Several labels, and a recurrent network

With a multi-label schema the module returns one logit per label and
`predict` gives a 0/1 vector. `input_shape` reshapes the features of an
instance before they reach the module: here each instance holds a window
of 6 readings of 3 sensors, stored flat.

```python
from fugaxml.deep import FocalLoss
from fugaxml.stream import MultiLabelNumpyStream


class Recurrent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(3, 12, batch_first=True)
        self.head = torch.nn.Linear(12, 2)

    def forward(self, x):                       # (batch, 6, 3)
        return self.head(self.lstm(x)[0][:, -1])


windows = rng.normal(size=(3000, 6, 3))
labels = np.stack([windows[:, -1, 0] > windows[:, 0, 0],           # the first sensor ends higher than it started
                   windows[:, :, 1].mean(axis=1) > 0.3], axis=1).astype(int)
stream = MultiLabelNumpyStream(windows.reshape(3000, -1), labels)
torch.manual_seed(0)
learner = TorchLearner(stream.get_schema(), Recurrent(), loss=FocalLoss(gamma=2.0),
                       optimizer=partial(torch.optim.Adam, lr=0.01), input_shape=(6, 3))
results = prequential_evaluation(stream, learner, window_size=1000)
print("macro-F1 by window:", [round(f, 1) for f in results.windowed.macro_f1()])
```

<!-- output -->
```text
macro-F1 by window: [51.9, 80.1, 85.3]
```

`FocalLoss` gives less weight to what is already predicted well. The
default is binary cross-entropy.
[The comparison of the two](../reports/2026-12-22-deep-learning.md) on a
stream with rare labels says how much it helped; step 7 has a third loss
for rare labels.

`python/examples/lstm_per_machine.py` is a longer example: one learner per
machine, each reading the last 12 readings of its machine.

## 5. Stop and continue

A checkpoint holds the weights, the optimiser, the instances waiting for
a step, the replay buffer and the random generators, so a learner stopped
in the middle of a micro-batch continues as if it had not stopped.

```python
import os

learner.train(next(iter(MultiLabelNumpyStream(windows.reshape(3000, -1), labels))))
print("waiting when saved:", len(learner._pending))
learner.save_checkpoint("learner.pt")
resumed = TorchLearner.from_checkpoint("learner.pt", module=Recurrent())   # a new module; it receives the saved weights
print("waiting when resumed:", len(resumed._pending), "- steps so far:", resumed.telemetry["updates"])
print("file: %d kB" % (os.path.getsize("learner.pt") // 1000))
```

<!-- output -->
```text
waiting when saved: 9
waiting when resumed: 9 - steps so far: 187
file: 27 kB
```

The module, the loss and the optimiser builder are saved as objects when
Python can pickle them (classes and functions defined in a module that
can be imported, `functools.partial`); then `from_checkpoint(path)` is
enough. One that cannot, such as a `lambda` or a class typed in a notebook
(the `Recurrent` above), is built again and passed, as here.
Inside a `DelayedLabels` session the learner is saved and restored with
the session.

## 6. Labels that are not all known

A multi-label target may hold `-1` for a label that is not known (not
yet, or never). Those labels give no loss and no gradient, and the step
averages over the known ones: the default loss and the focal losses are
masked. Here four labels in ten are hidden.

```python
from fugaxml.evaluation import MultiLabelEvaluator
from fugaxml.stream import MultiLabelInstance

schema = stream.get_schema()
given = labels.copy()
given[rng.random(labels.shape) < 0.4] = -1      # not known
torch.manual_seed(0)
learner = TorchLearner(schema, Recurrent(), loss=FocalLoss(), optimizer=partial(torch.optim.Adam, lr=0.01), input_shape=(6, 3))
evaluator = MultiLabelEvaluator()
for window, y_true, y_given in zip(windows.reshape(3000, -1), labels, given):
    prediction = learner.predict(MultiLabelInstance(schema, window, y_true))
    evaluator.update(y_true, prediction)            # measured against every true label
    learner.train(MultiLabelInstance(schema, window, y_given))
print("labels given:", int((given >= 0).sum()), "of", given.size, "- accepts unknown labels:", learner.accepts_unknown_labels)
print("macro-F1: %.1f" % evaluator.macro_f1())
```

<!-- output -->
```text
labels given: 3621 of 6000 - accepts unknown labels: True
macro-F1: 66.8
```

A loss of your own receives the `-1` too; it has to return one value per
label, and what it returns for the unknown ones is discarded.

## 7. Rare labels: the adaptive focal loss with learned thresholds

`AdaptiveFocalLoss` weighs the positives of each label by how rare the
label has been on the stream. It raises the probabilities of rare labels,
so at a threshold of 0.5 it predicts too many positives; it is meant to
be used with `OnlineThresholds`, which learns one threshold per label.
`MultiLabelProbabilisticEvaluator` measures the probabilities themselves,
label by label, whatever the threshold.

```python
from fugaxml.deep import AdaptiveFocalLoss
from fugaxml.evaluation import MultiLabelProbabilisticEvaluator
from fugaxml.multilabel import OnlineThresholds

rare = np.stack([windows[:, :, 0].max(axis=1) > 1.8,               # about 1 window in 5
                 windows[:, :, 1].mean(axis=1) > 0.6], axis=1).astype(int)   # about 1 in 14
torch.manual_seed(0)
learner = OnlineThresholds(TorchLearner(schema, Recurrent(), loss=AdaptiveFocalLoss(),
                                        optimizer=partial(torch.optim.Adam, lr=0.01), input_shape=(6, 3)))
at_half, learned, probabilities = MultiLabelEvaluator(), MultiLabelEvaluator(), MultiLabelProbabilisticEvaluator()
for window, y_true in zip(windows.reshape(3000, -1), rare):
    instance = MultiLabelInstance(schema, window, y_true)
    decision, proba = learner.predict_with_context(instance)
    at_half.update(y_true, (proba >= 0.5).astype(int))
    learned.update(y_true, decision)
    probabilities.update(y_true, proba)
    learner.train(instance, context=proba)
print("share of positives:", rare.mean(axis=0).round(3).tolist())
print("thresholds learned:", learner.thresholds.round(2).tolist())
print("macro-F1 at 0.5: %.1f  with learned thresholds: %.1f" % (at_half.macro_f1(), learned.macro_f1()))
print({k: round(v, 3) for k, v in probabilities.metrics_dict().items()})
print(probabilities.per_label().round(3).to_string())
```

<!-- output -->
```text
share of positives: [0.201, 0.069]
thresholds learned: [0.48, 0.62]
macro-F1 at 0.5: 48.6  with learned thresholds: 51.7
{'instances': 3000.0, 'macro_roc_auc': 0.914, 'macro_pr_auc': 0.678, 'macro_brier': 0.144, 'macro_log_loss': 0.458, 'macro_ece': 0.25}
   instances  roc_auc  pr_auc  brier  log_loss    ece
0     3000.0    0.890   0.712  0.145     0.461  0.198
1     3000.0    0.939   0.643  0.144     0.455  0.302
```

[The measurements](../reports/2026-12-27-deep-learning-0.9.md) compare the
three losses with and without learned thresholds.

## 8. Predict a block at once

`predict_batch(X)` and `predict_proba_batch(X)` give the answers of
`predict` and `predict_proba` for the rows of an array, `block` rows per
pass of the module (1,024 unless changed). `prequential_evaluation(...,
batch_size=n)` uses them: it predicts `n` instances before learning any.

```python
import time

inner = learner.learner                       # the TorchLearner inside OnlineThresholds
rows = windows.reshape(3000, -1)
start = time.perf_counter()
one_by_one = np.array([inner.predict_proba(MultiLabelInstance(schema, row, rare[0])) for row in rows])
middle = time.perf_counter()
in_blocks = inner.predict_proba_batch(rows)
end = time.perf_counter()
print("same probabilities:", bool(np.allclose(one_by_one, in_blocks, atol=1e-6)))
print("faster in blocks:", (middle - start) > 5 * (end - middle))
```

<!-- output -->
```text
same probabilities: True
faster in blocks: True
```

## 9. Regression targets of any size

A network starts by answering values near 0 and moves in small steps, so
a target in the thousands is learned slowly. `normalize_targets=True`
trains the module on `(y - mean) / deviation` of the targets seen so far
and gives predictions back in the units of `y`.

```python
from fugaxml.stream import RegressionInstance

target = 5000.0 + 300.0 * (np.sin(X[:, 0]) + X[:, 1] ** 2)
for normalise in (False, True):
    torch.manual_seed(0)
    numbers = NumpyStream(X, target, target_type="numeric")
    learner = TorchLearner(numbers.get_schema(), torch.nn.Sequential(torch.nn.Linear(8, 24), torch.nn.ReLU(), torch.nn.Linear(24, 1)),
                           optimizer=partial(torch.optim.Adam, lr=0.01), normalize_targets=normalise)
    errors = []
    for instance in numbers:
        errors.append(abs(learner.predict(instance) - instance.y_value))
        learner.train(instance)
    print("normalize_targets=%s: mean absolute error of the last 1,000: %.0f" % (normalise, np.mean(errors[-1000:])))
print("deviation of the target: %.0f" % target.std())
```

<!-- output -->
```text
normalize_targets=False: mean absolute error of the last 1,000: 5176
normalize_targets=True: mean absolute error of the last 1,000: 105
deviation of the target: 467
```

## 10. A GPU, and mixed precision

`device="cuda"` puts the module and every step on the GPU.
`mixed_precision=True` runs the module in half precision
(`torch.autocast`: float16 on a GPU with gradient scaling, bfloat16 on a
CPU); the loss stays in float32. Both are worth it only for modules far
larger than the ones of this page:
[the measurements](../reports/2026-12-27-deep-learning-0.9.md) say from
what size.

<!-- skip -->
```python
learner = TorchLearner(schema, module, device="cuda", mixed_precision=True)
```

## 11. How much it forgets

When the stream is a sequence of tasks, score the learner on a test set
of every task after each one and give the matrix to `continual_metrics`.
Here the second task is the first with the features in another order;
`predict_batch` scores a test set in one call.

```python
from fugaxml.evaluation import continual_metrics
from fugaxml.stream import LabeledInstance

orders = [np.arange(8), rng.permutation(8)]
tests = [(X[2000:][:, order], y[2000:]) for order in orders]
for replay in (None, ReservoirReplay(1000)):
    torch.manual_seed(0)
    module = torch.nn.Sequential(torch.nn.Linear(8, 24), torch.nn.ReLU(), torch.nn.Linear(24, 2))
    learner = TorchLearner(NumpyStream(X, y).get_schema(), module, optimizer=partial(torch.optim.Adam, lr=0.01), replay=replay)
    matrix = []
    for order in orders:
        for row, label in zip(X[:2000][:, order], y[:2000]):
            learner.train(LabeledInstance(learner.schema, row, int(label)))
        learner.flush()
        matrix.append([float((learner.predict_batch(rows) == truth).mean()) for rows, truth in tests])
    print("replay:", replay is not None, {k: round(v, 3) for k, v in continual_metrics(matrix).items()})
```

<!-- output -->
```text
replay: False {'average_accuracy': 0.712, 'backward_transfer': -0.429, 'forgetting': 0.429, 'learning_accuracy': 0.926}
replay: True {'average_accuracy': 0.738, 'backward_transfer': -0.344, 'forgetting': 0.344, 'learning_accuracy': 0.91}
```

`forgetting` is how much of the best score on earlier tasks was lost,
`backward_transfer` the change since each task was learned (negative is
forgetting) and `learning_accuracy` the score on each task right after
learning it, a measure of plasticity. With the scores of the untrained
model (`baseline=`) it also gives `forward_transfer`, and with those of a
model trained on all the tasks together (`reference=`), `intransigence`.

## Limits

- One learner per module and one thread per learner.
- `normalize_targets` uses the mean and deviation of the targets seen so
  far: they move, so a stream whose level drifts keeps being rescaled.
- An instance whose labels are all unknown is not stored, so it does not
  count towards `update_every`.
- A step on a single instance fails with layers that need more, such as
  batch normalisation in training mode.
- A checkpoint is a pickle: load only files that you wrote or trust.
