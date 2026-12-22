# Multi-label classification

In multi-label classification an instance can have several labels at once
(a news item about both "economy" and "politics"), or none. The target is a
vector of 0 and 1 with one position per label. This is not the same as
multiclass classification, where each instance has exactly one class, and
FugaxML keeps the two apart: a multi-label schema is refused by learners
written for one class per instance instead of being misread.

What exists today:

| Piece | Status |
|---|---|
| Schema, instance and array stream with a vector target | implemented and tested |
| Metrics: Macro-F1, Micro-F1, Hamming loss, exact match | implemented and tested |
| `prequential_evaluation` and `DelayedLabels` | implemented and tested |
| Learners: `OnlineAdapterLearner` and `DriftAwareFoundationLearner` (foundation models, PyTorch) | implemented, tested and measured on PTB-XL (ECGs with several diagnoses) |
| Learners from the classifiers of the library: `BinaryRelevance`, `ClassifierChain` | implemented, tested and measured on five public datasets |
| Reading multi-label files (ARFF dense or sparse, CSV) | implemented and tested |

## The data

```python
import numpy as np

from fugaxml.stream import MultiLabelNumpyStream

rng = np.random.default_rng(0)
X = rng.normal(size=(2_000, 4))
Y = np.stack([X[:, 0] > 0, X[:, 1] > 0, X[:, 0] + X[:, 1] > 1], axis=1).astype(int)

stream = MultiLabelNumpyStream(X, Y, label_names=["warm", "humid", "storm"])
schema = stream.get_schema()
instance = stream.next_instance()
print(schema.is_multilabel(), schema.is_classification(), schema.get_num_labels(), schema.label_names)
print(instance.y_labels)
```

<!-- output -->
```text
True False 3 ['warm', 'humid', 'storm']
[1 0 0]
```

- `MultiLabelNumpyStream(X, Y)`: `X` is `(instances, features)`, `Y` is
  `(instances, labels)` and holds only 0 and 1 (anything else raises).
- `MultiLabelSchema(feature_names, label_names)`: `is_multilabel()` is True;
  `is_classification()` and `is_regression()` are False; `get_num_labels()`
  is the length of the target; `get_num_classes()` raises.
- `MultiLabelInstance`: `y_labels` is the 0/1 vector.
  `MultiLabelInstance.from_array(schema, x, y_labels)` checks its length and
  values.

## A learner and its evaluation

Any object with `predict(instance)` returning a 0/1 vector and
`train(instance)` is a multi-label learner. This one keeps one logistic
regression per label, to show the contract without any optional package:

```python
from fugaxml.evaluation import prequential_evaluation


class OneLogisticPerLabel:
    def __init__(self, schema, rate=0.1):
        self.w = np.zeros((schema.get_num_labels(), schema.get_num_attributes() + 1))
        self.rate = rate

    def predict_proba(self, instance):
        return 1 / (1 + np.exp(-self.w @ np.append(instance.x, 1.0)))

    def predict(self, instance):
        return (self.predict_proba(instance) >= 0.5).astype(int)

    def train(self, instance):
        x = np.append(instance.x, 1.0)
        self.w += self.rate * np.outer(instance.y_labels - self.predict_proba(instance), x)


stream.restart()
results = prequential_evaluation(stream, OneLogisticPerLabel(schema), window_size=500)
for name, value in results.cumulative.metrics_dict().items():
    print(f"{name:13s} {value:.2f}")
print("F1 of each label:", results.cumulative.per_label_f1().round(1))
```

<!-- output -->
```text
instances     2000.00
macro_f1      96.72
micro_f1      97.26
hamming_loss  2.22
exact_match   93.80
F1 of each label: [98.2 97.8 94.2]
```

The metrics, all as percentages:

| Metric | Meaning |
|---|---|
| `macro_f1` | the F1 of each label, averaged over the labels: every label counts the same, however rare |
| `micro_f1` | one F1 over all (instance, label) decisions: frequent labels weigh more |
| `hamming_loss` | the share of (instance, label) decisions that are wrong; lower is better |
| `exact_match` | the share of instances with every label right |

**Labels without positives.** The F1 of a label that has had no positive,
neither true nor predicted, is 0/0. Such a label is left out of `macro_f1`
(it is not counted as 0 or as 100), and its entry in `per_label_f1()` is NaN.
If no label has an F1 yet, `macro_f1` is NaN; `micro_f1` is NaN while there
has been no positive at all. A missing prediction (`None`) counts as all
zeros.

`results.windowed` holds the same metrics over the last `window_size`
instances; `batch_size=N` evaluates in blocks and `DelayedLabels` accepts
0/1 vectors as labels (see [evaluation protocols](evaluation-protocols.md)).

## Ready learners: binary relevance, classifier chains and ensembles

Any classifier of the library becomes a multi-label learner in one line:

```python
from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree
from fugaxml.multilabel import BinaryRelevance, ClassifierChain, EnsembleOfChains

learners = {
    "binary relevance, Hoeffding tree": BinaryRelevance(schema, HoeffdingTree),
    "classifier chain, Hoeffding tree": ClassifierChain(schema, HoeffdingTree),
    "classifier chain, forest of 5": ClassifierChain(schema, lambda s: AdaptiveRandomForestClassifier(s, ensemble_size=5, random_seed=1)),
    "ensemble of 5 chains, Hoeffding tree": EnsembleOfChains(schema, HoeffdingTree, n_chains=5, seed=1),
}
for name, learner in learners.items():
    stream.restart()
    m = prequential_evaluation(stream, learner).cumulative
    print(f"{name:38s} macro-F1 {m.macro_f1():5.1f}  Hamming loss {m.hamming_loss():4.1f}  exact match {m.exact_match():5.1f}")
print(learners["classifier chain, Hoeffding tree"].predict_proba(instance).round(2))
```

<!-- output -->
```text
binary relevance, Hoeffding tree       macro-F1  92.9  Hamming loss  3.4  exact match  90.2
classifier chain, Hoeffding tree       macro-F1  91.9  Hamming loss  4.2  exact match  88.2
classifier chain, forest of 5          macro-F1  96.1  Hamming loss  2.2  exact match  93.9
ensemble of 5 chains, Hoeffding tree   macro-F1  93.4  Hamming loss  3.4  exact match  90.2
[1. 0. 0.]
```

- **`BinaryRelevance(schema, base)`** keeps one binary classifier per label,
  each trained on "has this label or not". Labels are treated as unrelated.
- **`ClassifierChain(schema, base, order=None, seed=None)`** does the same,
  but the classifier of each label also reads the labels before it in the
  chain as extra features: the true ones while training, its own
  predictions while predicting. So it can learn that "storm" goes with
  "humid". `order` is a permutation of the label positions (default: the
  order of the schema); `seed` draws a random one. `chain.order` tells it.
- **`EnsembleOfChains(schema, base, n_chains=10, seed=1)`** keeps several
  chains, each with a random order of the labels and its own sample of the
  stream (online bagging), and predicts a label when at least half of them
  do. `predict_proba` is the share of chains that predict each label. It
  costs `n_chains` times a chain.
- `base` is a classifier class or a function from a schema to a classifier,
  so any option of the classifier can be set.
- `predict` returns the 0/1 vector (a label is 1 when its probability
  reaches 0.5; all zeros before anything is learned) and `predict_proba`
  one probability per label. `learner.learners` are the classifiers, in
  chain order.
- Memory and time are those of one classifier per label. Nothing is kept
  beyond the classifiers.

## A threshold per label, learned online

With 0.5 for every label, a rare label is seldom predicted: the learner
rarely gives it a probability that high. `OnlineThresholds` wraps a
multi-label learner and learns one threshold per label while the stream
runs:

```python
import numpy as np

from fugaxml.classifier import NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.multilabel import BinaryRelevance, OnlineThresholds
from fugaxml.stream import MultiLabelNumpyStream

rng = np.random.default_rng(0)
X = rng.normal(size=(3_000, 4))
Y = np.stack([X[:, 0] > 0, X[:, 1] + rng.normal(0, 1.0, 3_000) > 1.9], axis=1).astype(int)
print(f"share of instances with each label: {Y.mean(axis=0).round(2)}")

stream = MultiLabelNumpyStream(X, Y, label_names=["common", "rare"])
plain = BinaryRelevance(stream.get_schema(), NaiveBayes)
tuned = OnlineThresholds(BinaryRelevance(stream.get_schema(), NaiveBayes))
for name, learner in (("0.5 for every label", plain), ("thresholds learned online", tuned)):
    stream.restart()
    m = prequential_evaluation(stream, learner).cumulative
    print(f"{name:26s} F1 per label {m.per_label_f1().round(1)}  macro-F1 {m.macro_f1():.1f}  Hamming loss {m.hamming_loss():.1f}  exact match {m.exact_match():.1f}")
print("thresholds:", tuned.thresholds)
```

<!-- output -->
```text
share of instances with each label: [0.5  0.09]
0.5 for every label        F1 per label [98.6 26. ]  macro-F1 62.3  Hamming loss 5.2  exact match 89.7
thresholds learned online  F1 per label [98.5 42.3]  macro-F1 70.4  Hamming loss 7.7  exact match 84.7
thresholds: [0.47 0.25]
```

- **`OnlineThresholds(learner, bins=100, decay=1.0, min_positives=5)`**
  takes any multi-label learner with `predict_proba`: those of this page
  and the foundation learners below. Use it as the learner: `predict`,
  `predict_proba` and `train` are the same calls.
- When it trains on an instance it first counts the probabilities the
  learner gave for it, with the true labels, and each label then uses the
  threshold with the best F1 on those counts. A label keeps 0.5 until it
  has been seen `min_positives` times.
- `decay` below 1 (for example 0.999) makes older instances count less,
  for streams that change.
- With late labels or evaluation in blocks the probabilities counted are
  the ones given when the instance was predicted, not what the learner
  would say when the label arrives. `DelayedLabels` and
  `prequential_evaluation` take care of it; in a loop of your own use
  `prediction, context = tuned.predict_with_context(instance)` and later
  `tuned.train(instance, context=context)`
  ([how it works](evaluation-protocols.md#what-a-learner-computed-when-it-predicted)).
- What it costs: it predicts more labels, so more of them are wrong. In
  the example the rare label goes from 26 to 42 of F1 and exact match from
  89.7 to 84.7. On the datasets we measured, macro-F1 rose in 16 of 20
  runs and exact match fell in 11
  ([report](reports/2026-12-11-multilabel.md), "Thresholds learned
  online"). Use it when missing a rare label is the costly mistake; leave
  it out when every wrong label is.

## Reading a file

```python
import os
import tempfile

from fugaxml.multilabel import multilabel_stream_from_file

path = os.path.join(tempfile.mkdtemp(), "weather.csv")
with open(path, "w") as f:
    f.write("temperature,pressure,rain,wind\n12.5,1010,1,0\n20.0,1021,0,0\n9.1,998,1,1\n")

from_file = multilabel_stream_from_file(path, labels=2)      # the last two columns are the labels
print(from_file.get_schema().feature_names, from_file.get_schema().label_names, len(from_file))
print(from_file.next_instance().y_labels)
```

<!-- output -->
```text
['temperature', 'pressure'] ['rain', 'wind'] 3
[1 0]
```

- `labels` says which columns are the labels: `n` for the last `n`, `-n` for
  the first `n`, or a list of column names.
- `.csv`: a header row and numbers. `.arff`: dense or sparse rows, numeric
  and nominal attributes, as the MULAN and MEKA collections distribute
  them (in MEKA files the labels come first: `labels=-14` for Yeast). A
  nominal feature is read as the position of its value; `?` is NaN.
- Label columns must hold 0 and 1 only; anything else raises `ValueError`
  naming the column. So does a file with no feature column left.
- The whole file is read into memory.

## What we measured

Test-then-train in file order on five public datasets (macro-F1, percent;
the first 10,000 instances of the two large ones):

| | Yeast | Scene | Music | TMC2007-500 | 20NG |
|---|---|---|---|---|---|
| Binary relevance, Naive Bayes | 44.4 | 60.5 | 63.0 | 35.3 | 40.9 |
| Binary relevance, Hoeffding tree | 30.1 | 59.1 | 48.1 | 34.8 | 45.3 |
| Classifier chain, Hoeffding tree | 32.1 | 62.0 | 48.4 | 35.0 | 45.6 |
| Binary relevance, random forest of 10 | 29.5 | 88.5 | 53.6 | 40.3 | 47.0 |
| Classifier chain, random forest of 10 | 30.6 | 89.1 | 58.0 | 40.7 | 48.0 |

Over the three base classifiers and five datasets, a chain was above binary
relevance with the same classifier in 13 comparisons of 15 (by 0.1 to 4.4
points), equal in one and 0.1 below in one, for about the same time. Which base classifier is best depends on
the dataset. An ensemble of 10 chains of Hoeffding trees was 2.0 to 4.2
points above one chain on the three small datasets and 1.3 to 4.5 below
on the two with many rare labels, where its vote predicts a rare label
less often (lower Hamming loss, lower macro-F1); with Naive Bayes it
did not help.

The foundation learners were measured on 3,000 ECG records of PTB-XL (one
lead, five diagnostic groups, 1.26 labels per record; macro-F1):

| Input and learner | Chronos-T5 tiny | Chronos-Bolt tiny | Chronos-3 tiny |
|---|---|---|---|
| Frozen embeddings, binary relevance with a forest of 10 | 22.3 | 25.5 | 27.8 |
| `OnlineAdapterLearner`, linear head | 32.3 | 35.3 | 35.3 |
| `OnlineAdapterLearner`, LoRA rank 8 | 32.8 | 36.3 | 43.0 |

The raw signal with the same forest gives 12.4. Every table, with the
other metrics, the times and a cross-check of the chain against river, is
in the [multi-label report](reports/2026-12-11-multilabel.md).

## With a foundation model

`OnlineAdapterLearner` and `DriftAwareFoundationLearner` accept a multi-label
schema when their instances are time series (PyTorch backend,
`pip install 'fugaxml[foundation]'`):

<!-- skip -->
```python
from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner

model = FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch")
learner = OnlineAdapterLearner(schema, model, adapter=LoRA(rank=8))   # schema: a MultiLabelSchema over windows
learner.predict_proba(instance)        # one probability per label; they do not add up to 1
learner.predict(instance)              # 0/1 vector: label i is 1 when its probability reaches thresholds[i]
learner.thresholds = np.array([0.5, 0.3, 0.7])   # one threshold per label, 0.5 by default
```

What changes with a multi-label schema:

- the head has one output per label and the loss is binary cross-entropy on
  each label (`BCEWithLogitsLoss`), averaged over the labels;
- replay works as before with `ReservoirReplay`, `FIFOReplay` and
  `PrioritizedReplay`; `ClassBalancedReplay` raises, because an instance has
  no single class to balance by;
- `distill` keeps the stored outputs of replayed instances as before (they
  are the per-label logits);
- the drift signal `"error"` is the share of labels that were wrong for the
  instance (its Hamming loss), and `"confidence"` is how far the
  probabilities are from 0 and 1;
- checkpoints (`save_checkpoint`) include the thresholds.

## Common mistakes

- Encoding several labels as one class per combination. With 10 labels that
  is up to 1,024 classes, most of them never seen.
- Reading `predict_proba` as a distribution. Each number is the probability
  of one label on its own.
- Judging by `exact_match` alone: it is 0 for an instance with nine labels
  right out of ten.

## Labels that are not known

A target can hold -1 for a label whose value is not known (the inspection
that would tell has not been done). The evaluators leave those positions
out of every count; an instance with no known label is not counted.
`BinaryRelevance` and `OnlineThresholds` learn from the known ones and
leave the classifiers of the others alone. A `ClassifierChain` raises:
each of its classifiers reads the labels before it. `Instance.from_array`
and the file readers still require 0 and 1; build a partial target with
`MultiLabelInstance(schema, x, y)`. `DelayedLabels` refuses a partial
label for a learner that does not declare `accepts_unknown_labels`; the
foundation learners do not, and calling their `train` directly with a -1
is not checked. With `DelayedLabels` the missing labels can come later:
[labels of one observation at different times](evaluation-protocols.md#labels-of-one-observation-at-different-times).

## Tests

`python/tests/test_multilabel.py`: the contract and its refusals, the metrics
against values computed by hand (including a label that never occurs),
evaluation and delayed labels, and the foundation learners (probabilities,
thresholds, replay, checkpoint, drift signal). Run them with
`pytest python/tests/test_multilabel.py`.
`python/tests/test_multilabel_learners.py`: binary relevance learns each
label, a chain gives each classifier the true labels before it when
training and its own predictions when predicting, orders and their errors,
and the reader on dense and sparse ARFF and CSV with its refusals, and
the thresholds learned online (counts by hand, decay, refusals, a rare
label, pickling). The
measurements: `python docs/reports/multilabel/bench_multilabel.py DATA_DIR`
and `bench_ptbxl.py`.

## Limits

- Binary relevance and chains run one classifier per label from Python:
  with many labels and a forest as base they are slow (20 labels, 10,000
  instances and a forest of 10 trees took about 2 minutes).
- A chain uses one fixed order. Ensembles of chains with different orders
  are not implemented; build several with different `seed` yourself.
- The reader loads the whole file; label columns must already be 0 and 1.
- The foundation learners read one variable per instance (a window of one
  series).
