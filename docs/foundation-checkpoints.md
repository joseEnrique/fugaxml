# Saving a foundation learner and resuming it

A learner that adapts online holds much more than weights: an optimiser, a
replay buffer, instances waiting for the next step, a drift detector. This
page shows how to stop such a learner and continue later, in another process
or on another machine, exactly as if it had never stopped.

There are two operations, for two needs:

| | Saves | Use it to |
|---|---|---|
| `save_adapter(path)` / `load_adapter(path)` | the trained weights (head and LoRA) | deploy a trained model, share weights; small file |
| `save_checkpoint(path)` / `from_checkpoint(path)` | everything | pause and resume learning without any change in behaviour |

Both are for `OnlineAdapterLearner` and `DriftAwareFoundationLearner`
(PyTorch backend, `pip install 'fugaxml[foundation]'`).
`OnlineInContextLearner` has its own, simpler checkpoint,
[described below](#the-in-context-learner), and so have
[`OnlineForecaster`](#the-forecaster) and
[`FoundationAutoML`](#the-automl-selector). `OnlineTransferLearner` keeps
its `save`/`load`.

## Save, load, continue

```python
import numpy as np

from fugaxml.drift.detectors import ADWIN
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA
from fugaxml.stream import NumpyStream

# 600 windows of 64 values: a trend or a wave; the labels swap at 300.
rng = np.random.default_rng(0)
t = np.arange(64)
kinds = rng.integers(0, 2, 600)
X = np.where(kinds[:, None] == 0, 0.05 * t, np.sin(t / 3)) + rng.normal(0, 0.2, (600, 64))
y = np.where(np.arange(600) < 300, kinds, 1 - kinds)
instances = list(NumpyStream(X, y))
schema = NumpyStream(X, y).get_schema()

model = FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch")
learner = DriftAwareFoundationLearner(schema, model, ADWIN(), "continuous", adapter=LoRA(rank=4), update_every=16)
for instance in instances[:400]:
    learner.predict(instance)
    learner.train(instance)

learner.save_checkpoint("learner.pt")
print(learner.telemetry["updates"], "steps,", learner.telemetry["drifts"], "drifts detected,", len(learner.replay), "instances in replay")
```

<!-- output -->
```text
25 steps, 2 drifts detected, 64 instances in replay
```

Later, in a new process:

```python
resumed = DriftAwareFoundationLearner.from_checkpoint("learner.pt")
print(resumed.telemetry["updates"], "steps,", resumed.telemetry["drifts"], "drifts detected,", len(resumed.replay), "instances in replay")

same = all(np.array_equal(resumed.predict_proba(i), learner.predict_proba(i)) for i in instances[400:420])
print("same predictions:", same)
for instance in instances[400:]:
    resumed.predict(instance)
    resumed.train(instance)
```

<!-- output -->
```text
25 steps, 2 drifts detected, 64 instances in replay
same predictions: True
```

`from_checkpoint` loads the pretrained model again from its id and pinned
revision (from the local cache, or the network if it is not there), creates
the learner with the settings it had, and puts the state back. Pass
`device="cuda"` to resume on another device.

## What a checkpoint contains

| State | Why it matters |
|---|---|
| Trained weights: head and LoRA | the model itself |
| Settings the learner was created with | the same learner is rebuilt, no arguments to repeat |
| Base model: id, revision, architecture, embedding size | validated on load; the pretrained weights themselves are not stored |
| Optimiser (AdamW moments and step counts) | the next step has the same size and direction |
| Learning rates, including a boost in progress and the automatic head rate | |
| Replay buffer with its random generator and its stored outputs (distillation) | the same instances are replayed |
| Instances waiting for the next step | a stop in the middle of a microbatch loses nothing |
| Accumulated gradients (`accumulate` > 1) | |
| PyTorch's random generators | LoRA dropout draws the same masks |
| Running mean and deviation of a regression target | predictions keep their scale |
| EWC anchor and Fisher information | |
| Drift-aware learners: the detector, the policy's counters, the adaptation window, the recent instances, the embedding mean, the stored adapters per concept, the events | |
| Counters (`telemetry`), multi-label thresholds | |

The file is written with `torch.save` and holds pickled objects (the detector,
the buffer): **load only checkpoints you trust**, as with any pickle.

## How exact is the resumption

On CPU, a run that is saved, loaded and continued gives the same predictions
as an uninterrupted run, bit for bit. The tests check this for a learner
that uses every feature at once (LoRA with dropout, prioritised replay,
distillation, EWC, gradient accumulation, drift detection with adapter
switching), stopped both at a step boundary and in the middle of a
microbatch.

On GPU the restored state is the same, but CUDA operations are not
guaranteed to be bitwise reproducible, so later predictions can differ in
the last decimals. Resuming on a different device than the one saved from
has the same caveat.

## Models made with `from_torch`

A model that you wrapped with `FoundationModel.from_torch` has no id that
FugaxML could load it from. The contract is: **you build the model again,
exactly as before, and pass it**.

<!-- skip -->
```python
def build_model():
    net = MyEncoder()
    net.load_state_dict(torch.load("my-pretrained-weights.pt"))
    return FoundationModel.from_torch(net, net, embedding_dim=128, name="my-encoder")

learner = OnlineAdapterLearner(schema, build_model(), adapter=LoRA(target_modules=("proj",)))
...
learner.save_checkpoint("learner.pt")

resumed = OnlineAdapterLearner.from_checkpoint("learner.pt", model=build_model())
```

The name and the embedding size are compared with the checkpoint; the
pretrained weights are your responsibility. Without `model=` the call raises
and says so. Models from the ready loaders (`load_timesfm`, `load_moment`)
record how they were loaded and need no `model=`.

## Errors on load

| Situation | Error |
|---|---|
| File made by a newer FugaxML (format number above the one this version reads) | `ValueError`: "checkpoint format N is newer ..." |
| File from `save_adapter` given to `from_checkpoint` | `ValueError`: "not a learner checkpoint (for trained weights only, use load_adapter)" |
| Checkpoint of the other learner class | `ValueError`, naming the class to use |
| `model=` is a different base model (id, revision, architecture or size) | `ValueError`: "the checkpoint was made with another base model: ..." |
| `model=` already carries adapters (it is in use by another learner) | `ValueError`: "... already has an adapter" |
| `from_torch` model and no `model=` | `ValueError` |

The format is versioned (`CHECKPOINT_FORMAT`, now 1). A later version of
FugaxML reads older formats or refuses them with a clear message; it never
loads a file it does not understand.

## The in-context learner

`OnlineInContextLearner` (TabICL, TabPFN) has no trained weights: its state
is the context. Its checkpoint holds the context buffer, the detector, the
counters and the rows the model was last given; you pass a new estimator of
the same kind and it is given those rows again:

<!-- skip -->
```python
learner.save_checkpoint("context.pkl")
resumed = OnlineInContextLearner.from_checkpoint("context.pkl", TabICLClassifier(device="cuda"))
```

Predictions continue as they were as far as the model's `fit` is
deterministic (exactly so with the scikit-learn model used in the tests).
An estimator of another class raises.

## The forecaster

`OnlineForecaster` saves the steps it keeps, its counters and, when it
adapts, the LoRA weights, the optimiser, the stored pairs and the random
generators:

```python
import os
import tempfile

import torch

from fugaxml.foundation import OnlineForecaster

folder = tempfile.mkdtemp()
series = 10 + 3 * np.sin(np.arange(400) / 5) + np.random.default_rng(0).normal(0, 0.1, 400)


def forecaster():
    bolt = FoundationModel.from_pretrained("amazon/chronos-bolt-tiny", backend="torch")
    return OnlineForecaster(bolt, prediction_length=12, context_length=128, adapter=LoRA(rank=2), update_every=8)


torch.manual_seed(0)
whole = forecaster()
for value in series[:300]:
    whole.update(value)

torch.manual_seed(0)
first = forecaster()
for value in series[:203]:                        # stops between two training steps
    first.update(value)
first.save_checkpoint(os.path.join(folder, "forecaster.ckpt"))
del first

resumed = OnlineForecaster.from_checkpoint(os.path.join(folder, "forecaster.ckpt"))
for value in series[203:300]:
    resumed.update(value)
print(resumed.telemetry["updates"], np.array_equal(resumed.forecast(), whole.forecast()))
```

<!-- output -->
```text
33 True
```

`from_checkpoint(path, model=None, device=None)` loads the base model again
from its id and revision, as the learners do; a `from_torch` model is
passed as `model`. A frozen forecaster (no adapter) can be saved too; its
file needs no PyTorch and works with the built-in backend.

## The AutoML selector

`FoundationAutoML` saves into a folder: the state of the selection
(history, budgets spent, the recent instances used to warm up challengers)
and one file for each candidate it has loaded, the incumbent and at most
one challenger. Each of those is saved with the candidate's own
`save_checkpoint(path)` if it has one, else its `save(path)`, else pickle.
The candidates that are not loaded are functions and need nothing: you give
the same dict again.

<!-- skip -->
```python
automl.save_checkpoint("selection/")
automl = FoundationAutoML.from_checkpoint("selection/", candidates)       # the same names, in the same order
```

A candidate that needs more than its file to be restored, such as an
`OnlineInContextLearner`, which needs its estimator, is restored by you:

<!-- skip -->
```python
def restore(name, path):
    if name == "TabICL":
        return OnlineInContextLearner.from_checkpoint(path, TabICLClassifier(device="cuda"))
    return None                                    # the others: the default way

automl = FoundationAutoML.from_checkpoint("selection/", candidates, restore=restore)
```

The time and candidate budgets continue from what had been spent. A resumed
selection makes the same choices as an uninterrupted one when its
candidates resume exactly (tested with stand-in learners at four stopping
points, and with a transfer learner and an adapter learner on the test
model). Other candidates, or another order, raise `ValueError`; so does
saving a candidate that offers none of the three ways.

## Common mistakes

- Using `save_adapter` to pause training. It restores the weights but not
  the optimiser, the buffer or the detector: learning restarts cold.
- Passing to `from_checkpoint` a model that another learner is using. Load
  a fresh one, or pass nothing.
- Expecting the pretrained weights inside the file. They are loaded from the
  model's id and revision, so the cache (or the network) must have them.

## Tests

`python/tests/test_foundation_continual.py` (`-k checkpoint`): equality with
an uninterrupted run at two stopping points, the stored outputs and pending
instances, every error above, and the `from_torch` contract.
`python/tests/test_foundation_tabular.py` (`-k checkpoint`): the in-context
learner. `python/tests/test_foundation_forecasting.py` (`-k loaders`, with
`FUGAXML_NETWORK_TESTS=1`): rebuilding TimesFM and MOMENT from a checkpoint;
the same file, `-k forecaster_checkpoint`: the forecaster, frozen, adapted
and with several variables and covariates, against an uninterrupted run.
`python/tests/test_foundation_automl.py` (`-k checkpoint`) and
`test_foundation_continual.py` (`-k automl_checkpoint`): the selector.

## Limits

- The selector's checkpoint is as exact as its candidates' own. With time
  budgets, a resumed run can differ from an uninterrupted one because the
  time spent is measured, not replayed.
- A checkpoint is tied to the base model's revision: it cannot be loaded on
  another revision or another model.
