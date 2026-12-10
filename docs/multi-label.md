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
| Learners: `OnlineAdapterLearner` and `DriftAwareFoundationLearner` (foundation models, PyTorch) | implemented and tested on the tiny test model; not yet measured on a public multi-label dataset |
| The classical learners (Hoeffding trees, ensembles, ...) | not available for multi-label |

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

## Tests

`python/tests/test_multilabel.py`: the contract and its refusals, the metrics
against values computed by hand (including a label that never occurs),
evaluation and delayed labels, and the foundation learners (probabilities,
thresholds, replay, checkpoint, drift signal). Run them with
`pytest python/tests/test_multilabel.py`.

## Limits

- No classical multi-label learner yet (binary relevance or classifier
  chains over the Rust models).
- No ARFF or CSV reader for multi-label files: build the arrays and use
  `MultiLabelNumpyStream`.
- The foundation learners were verified on the 16-dimension test model only.
