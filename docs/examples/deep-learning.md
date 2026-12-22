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

`FocalLoss` gives less weight to what is already predicted well;
`AdaptiveFocalLoss` also weights the positives of each label by how rare
they have been in the stream. The default is binary cross-entropy.
[The comparison of the three](../reports/2026-12-22-deep-learning.md) on a
stream with rare labels says when each one helped.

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

## Limits

- One learner per module and one thread per learner.
- The targets of a regression are not rescaled: scale them, or the
  learning rate, to their size.
- Labels given in parts (`-1` for a label not known yet) are not
  accepted.
- A step on a single instance fails with layers that need more, such as
  batch normalisation in training mode.
- A checkpoint is a pickle: load only files that you wrote or trust.
