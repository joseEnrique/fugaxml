# AutoML for foundation models

Which encoder? A tree on frozen embeddings, a trainable head, or LoRA? With
replay? With a drift detector? `FoundationAutoML` answers on the stream
itself: it tries the configurations you list, one at a time against the
current best, and keeps the one that predicts better, without ever loading
more than two models and within the budgets you set.

It is a learner like any other (`predict`, `train`), so it goes wherever a
learner goes: `prequential_evaluation`, `DelayedLabels`, your own loop.

Needs nothing by itself; the candidates need whatever they use
(`pip install 'fugaxml[foundation]'` for the PyTorch learners).

## A first example

```python
import numpy as np

from fugaxml.classifier import HoeffdingTree
from fugaxml.drift.detectors import ADWIN
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import (DriftAwareFoundationLearner, FoundationAutoML, FoundationModel, LoRA,
                                OnlineAdapterLearner, OnlineTransferLearner)
from fugaxml.stream import NumpyStream

# 1,500 windows of 64 values: a trend, a wave or a sawtooth. The labels are renamed at 900.
rng = np.random.default_rng(0)
t = np.arange(64)
kinds = rng.integers(0, 3, 1500)
shapes = np.stack([0.05 * t, np.sin(t / 3), (t % 16) / 8.0])
X = shapes[kinds] + rng.normal(0, 0.2, (1500, 64))
y = np.where(np.arange(1500) < 900, kinds, (kinds + 1) % 3)
stream = NumpyStream(X, y)
schema = stream.get_schema()


def load(model_id):
    return FoundationModel.from_pretrained(model_id, backend="torch")


candidates = {
    "bolt-tiny + Hoeffding tree": lambda: OnlineTransferLearner(schema, load("amazon/chronos-bolt-tiny"), HoeffdingTree),
    "t5-tiny, linear head": lambda: OnlineAdapterLearner(schema, load("amazon/chronos-t5-tiny")),
    "t5-tiny, LoRA, drift-aware": lambda: DriftAwareFoundationLearner(
        schema, load("amazon/chronos-t5-tiny"), ADWIN(), "continuous", adapter=LoRA(rank=4),
        on_drift=("clear_replay", "reset_head", "boost_learning_rate")),
}

automl = FoundationAutoML(schema, candidates, grace_period=200, cycles=None)
results = prequential_evaluation(stream, automl, optimise=False)

print(f"accuracy {results.cumulative.accuracy():.1f}, chosen: {automl.incumbent}")
for trial in automl.history:
    score = "" if trial["score"] is None else f"{trial['score']:.3f} in its last comparison, {trial['instances']} instances in all"
    print(f"  {trial['candidate']:28s} {trial['outcome']:22s} {score}")
print({k: v for k, v in automl.telemetry.items() if not k.endswith("seconds")})
```

<!-- output -->
```text
accuracy 79.1, chosen: bolt-tiny + Hoeffding tree
  bolt-tiny + Hoeffding tree   replaced               0.000 in its last comparison, 1200 instances in all
  t5-tiny, linear head         lost                   0.830 in its last comparison, 200 instances in all
  t5-tiny, LoRA, drift-aware   lost                   1.000 in its last comparison, 200 instances in all
  t5-tiny, linear head         lost                   1.000 in its last comparison, 200 instances in all
  t5-tiny, LoRA, drift-aware   lost                   1.000 in its last comparison, 200 instances in all
  t5-tiny, linear head         lost                   0.500 in its last comparison, 200 instances in all
  t5-tiny, LoRA, drift-aware   replaced               0.970 in its last comparison, 400 instances in all
  bolt-tiny + Hoeffding tree   incumbent              1.000 in its last comparison, 300 instances in all
  t5-tiny, linear head         being compared
{'instances': 1500, 'switches': 2}
```

## How it chooses

1. **Candidates are functions.** Each entry of `candidates` is a name and a
   function that builds a learner. Nothing is built, and no model is loaded,
   until its turn. The order of the dict is the order of the trials: put
   the cheap ones first.
2. **The incumbent.** The first candidate that fits the memory budget
   becomes the incumbent. Its predictions are the ones `predict` returns.
3. **A challenger.** The next candidate is built and first learns the last
   `warm_start` labelled instances (256 by default), so that it does not
   start from nothing against a model that has been learning for a while.
4. **A fair comparison.** For `grace_period` instances both predict each
   instance before either learns it. The challenger replaces the incumbent
   if its score over those instances is higher by more than `margin`.
   The score is the accuracy; for regression minus the mean absolute error;
   for multi-label minus the Hamming loss.
5. **Release.** The loser is freed (and the GPU cache emptied) before the
   next candidate is built. At most two candidates are in memory.
6. **Again, or not.** With `cycles=1` (default) each candidate is tried
   once and then the incumbent runs alone. With `cycles=None` the losers
   are tried again, in order, for as long as the budgets allow.

**No leakage.** A candidate is judged only by predictions it made before
seeing the labels, and warmed up only on instances that were already
labelled. The choice at any moment depends on the past alone.

**Labels that arrive later.** Under `DelayedLabels`, and in blocks, each
candidate is scored on what it predicted when the observation was seen
(the selector hands those predictions over as the
[context](evaluation-protocols.md#what-a-learner-computed-when-it-predicted)
of the observation). Both candidates are scored on an observation only if
both predicted it during the comparison that is still running. So:

- a challenger built after the prediction gets no score for it, and neither
  does the incumbent, which keeps the comparison over the same instances;
- the prediction of a candidate that was dropped before the label arrived
  is discarded;
- every loaded candidate still learns from the labelled instance.

A comparison therefore needs `grace_period` observations that were both
predicted and labelled while it ran: with labels that take `d` observations
to arrive, each comparison lasts about `d` observations longer.

### Multi-label: what is compared

With a multi-label schema the default score is minus the Hamming loss, in
which a rare label hardly weighs. `metric="macro_f1"` compares the mean F1
of the labels over the comparison (0 to 1; `margin` is then in those
units), and `metric=cost`, a function `cost(y_true, y_pred)` returning
the cost of one prediction, compares mean costs. Labels that are -1 in
`y_true` are left out of the first two. A cost function must be defined
at module level for `save_checkpoint` to work. Example:
[choosing a multi-label model by what matters](examples/probabilities-and-intervals.md#choosing-a-multi-label-model-by-what-matters).

## Budgets

| Parameter | Default | Meaning |
|---|---|---|
| `grace_period` | 256 | instances of each comparison |
| `warm_start` | 256 | recent labelled instances a challenger learns before its comparison (memory: this many instances) |
| `margin` | 0.0 | how much better a challenger must be |
| `cycles` | 1 | passes over the candidates; `None`: keep going |
| `max_candidates` | `None` | how many times a candidate may be built, the incumbent included |
| `time_budget` | `None` | seconds that challengers may cost in total: building, warming up, predicting and learning. When it runs out the current challenger is dropped and none is tried again |
| `memory_budget` | `None` | bytes that the incumbent and a challenger may use together |

Memory: give an estimate per candidate as `"name": (function, bytes)`. A
candidate whose estimate, added to the incumbent's, exceeds the budget is
not built at all. Without an estimate the candidate is built, measured (4
bytes per pretrained parameter of its model) and dropped at once if it does
not fit: it was in memory for that moment.

**Everything is counted.** `automl.telemetry["selection_seconds"]` is what
the challengers cost and `"incumbent_seconds"` what the incumbents cost;
`automl.history` has one entry per trial with its outcome, instances, score,
seconds and memory (outcome `"being compared"`, without a score, for a
challenger whose comparison has not ended). The time budget covers the whole cost of trying a
candidate, not only its predictions.

**When resources are not enough:**

| Situation | What happens |
|---|---|
| No candidate fits the memory budget | the constructor raises `ValueError` listing why each was refused |
| A candidate does not fit beside the incumbent | it is skipped (`"not built: memory budget"`) and tried again in a later cycle, when the incumbent may be smaller |
| The time budget runs out | the incumbent keeps predicting and learning alone; outcomes `"stopped: time budget"` and `"not tried: time budget"` |
| `max_candidates` reached | the rest are recorded as `"not tried: max_candidates"` |

## What we measured

Six candidates (three encoders; a tree, a forest, a linear head; LoRA with
and without replay and drift handling) on streams of 3,000 windows, each
candidate alone and then the selector. Accuracy in percent:

| | Abrupt drift | Recurring drift | ECG5000 | ElectricDevices |
|---|---|---|---|---|
| Worst candidate alone | 63.0 | 57.9 | 83.8 | 59.9 |
| Average of the six | 83.9 | 79.3 | 90.4 | 66.6 |
| Best candidate alone | 98.2 | 96.9 | 92.9 | 72.0 |
| AutoML, one pass | 80.7 | 88.1 | 92.0 | 66.0 |
| AutoML, `cycles=None` | 89.6 | 88.1 | 92.0 | 66.0 |
| AutoML, 40 MB of weights (only the first candidate fits) | 70.7 | 62.4 | 83.8 | 59.9 |

- The selector never beat the best fixed configuration. What it gives is
  protection from a bad choice, without knowing the answer beforehand.
- One pass costs about as much again as running one candidate; cycling for
  the whole stream, two to three times as much.
- On the abrupt stream one pass finished choosing before the drift and kept
  a candidate that the drift made poor. If your data can change, use
  `cycles=None` with a time budget.
- A candidate that starts slowly can lose a comparison of 256 instances and
  still be the best in the long run (ElectricDevices).

Full tables, what was chosen and the cost of each run:
[the AutoML report](reports/2026-12-10-foundation-automl.md).

## Stopping and resuming

`save_checkpoint(folder)` writes the state of the selection and the
learners that are loaded (the incumbent and, if there is one, the
challenger); `from_checkpoint(folder, candidates)` continues, with the same
dict of candidates:

```python
import tempfile

instances = list(NumpyStream(X, y))
first = FoundationAutoML(schema, candidates, grace_period=200, cycles=None)
hits = 0
for instance in instances[:700]:                       # stops in the middle of a comparison
    hits += first.predict(instance) == instance.y_index
    first.train(instance)
folder = tempfile.mkdtemp()
first.save_checkpoint(folder)
del first

resumed = FoundationAutoML.from_checkpoint(folder, candidates)
for instance in instances[700:]:
    hits += resumed.predict(instance) == instance.y_index
    resumed.train(instance)
print(f"accuracy {100 * hits / 1500:.1f}, chosen: {resumed.incumbent}, switches: {resumed.telemetry['switches']}")
```

<!-- output -->
```text
accuracy 79.1, chosen: bolt-tiny + Hoeffding tree, switches: 2
```

The result is that of the uninterrupted run above. Budgets continue from
what was spent. A candidate that needs more than its file to be restored
(an `OnlineInContextLearner` needs its estimator) is restored by a function
you pass as `restore`; see
[checkpoints](foundation-checkpoints.md#the-automl-selector).

## Common mistakes

- Expecting the best model of the whole stream. The selector sees each
  candidate for `grace_period` instances; a candidate that is better only
  after a later change is found only with `cycles=None`.
- Sharing one loaded model between candidates. Each function must load its
  own (`from_pretrained` inside the function): adapters are inserted into
  the model object.
- Counting only the incumbent's time. The cost of selection is in
  `telemetry["selection_seconds"]`; with `cycles=None` and no budget it
  roughly doubles the work for ever.
- A `grace_period` shorter than a candidate's own warm-up (for example the
  `warmup` of a drift-triggered policy): it is judged before it has learned.

## Tests

`python/tests/test_foundation_automl.py`, with stand-in learners so that no
model is needed: the best candidate is selected, never more than two are
alive, a challenger is warmed up on past instances only, each budget and
its recorded outcome, cycles, regression, and a checkpoint taken at four
different moments continues as the uninterrupted run. The measurements:
`python docs/reports/foundation/bench_automl.py cuda out.json`.

## Limits

- Candidates are compared one at a time against the incumbent, not all
  against all: with many similar candidates the order matters.
- With a time budget a resumed run can differ from an uninterrupted one:
  time is measured, not replayed.
- `predict_proba` is the incumbent's, if it has one.
- In a loop of your own with late labels, pass the context
  (`predict_with_context`, then `train(instance, context=...)`); without it
  the candidates are scored on what they predict when the label arrives.
- The memory measure counts pretrained weights, not activations, replay
  buffers or the classical model on top.
