# Several labels per instance

In a multi-label stream an instance can have any number of labels at once
(a photo is "beach" and "sunset", a comment is "joy" and "surprise"). The
target is a 0/1 vector with one position per label.

```python
import numpy as np

from fugaxml.stream import MultiLabelNumpyStream

rng = np.random.default_rng(0)
X = rng.normal(size=(5_000, 5))
Y = np.stack([
    X[:, 0] > 0,                                      # about half of the instances
    X[:, 1] + X[:, 2] > 0.5,                          # a third
    (X[:, 0] > 0) & (X[:, 3] > 0.8),                  # goes with the first label
    X[:, 4] + rng.normal(0, 1.0, 5_000) > 1.9,        # rare and noisy
], axis=1).astype(int)

stream = MultiLabelNumpyStream(X, Y, label_names=["warm", "humid", "storm", "hail"])
schema = stream.get_schema()
print(schema.get_num_labels(), "labels:", schema.label_names)
print("share of instances with each label:", Y.mean(axis=0).round(2))
print("first instance:", stream.next_instance().y_labels)
```

<!-- output -->
```text
4 labels: ['warm', 'humid', 'storm', 'hail']
share of instances with each label: [0.49 0.36 0.1  0.09]
first instance: [1 1 0 0]
```

## A learner in one line

Any classifier of the library becomes a multi-label learner.
`BinaryRelevance` keeps one classifier per label; a `ClassifierChain` also
gives each classifier the labels before it, so it can learn that "storm"
goes with "warm"; an `EnsembleOfChains` votes among chains with different
orders.

```python
from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.multilabel import BinaryRelevance, ClassifierChain, EnsembleOfChains

learners = {
    "binary relevance, Naive Bayes": BinaryRelevance(schema, NaiveBayes),
    "binary relevance, Hoeffding tree": BinaryRelevance(schema, HoeffdingTree),
    "classifier chain, Hoeffding tree": ClassifierChain(schema, HoeffdingTree),
    "ensemble of 5 chains, Hoeffding tree": EnsembleOfChains(schema, HoeffdingTree, n_chains=5, seed=1),
}
for name, learner in learners.items():
    stream.restart()
    m = prequential_evaluation(stream, learner).cumulative
    print(f"{name:38s} macro-F1 {m.macro_f1():5.1f}  Hamming loss {m.hamming_loss():4.1f}  exact match {m.exact_match():5.1f}")
```

<!-- output -->
```text
binary relevance, Naive Bayes          macro-F1  69.4  Hamming loss  5.0  exact match  81.4
binary relevance, Hoeffding tree       macro-F1  75.6  Hamming loss  4.2  exact match  84.0
classifier chain, Hoeffding tree       macro-F1  76.1  Hamming loss  4.2  exact match  84.3
ensemble of 5 chains, Hoeffding tree   macro-F1  77.8  Hamming loss  3.8  exact match  85.7
```

- **Macro-F1**: the F1 of each label, averaged. A rare label counts as much
  as a common one.
- **Hamming loss**: the share of label positions that are wrong.
- **Exact match**: the share of instances with every label right.

## The labels one by one

```python
stream.restart()
chain = ClassifierChain(schema, HoeffdingTree)
m = prequential_evaluation(stream, chain).cumulative
for label, f1 in zip(schema.label_names, m.per_label_f1()):
    print(f"{label:6s} F1 {f1:5.1f}")
stream.restart()
instance = stream.next_instance()
print("probabilities:", chain.predict_proba(instance).round(2), " prediction:", chain.predict(instance), " truth:", instance.y_labels)
```

<!-- output -->
```text
warm   F1  99.3
humid  F1  92.0
storm  F1  90.8
hail   F1  22.1
probabilities: [1.   0.81 0.   0.  ]  prediction: [1 1 0 0]  truth: [1 1 0 0]
```

The rare label is the weak one: its probability seldom reaches 0.5, so it
is seldom predicted.

## A threshold per label, learned on the stream

`OnlineThresholds` wraps any multi-label learner and learns, for each
label, the threshold that gives it the best F1 on what the stream has
shown so far, in place of 0.5 for all:

```python
from fugaxml.multilabel import OnlineThresholds

for name, learner in {
    "0.5 for every label": BinaryRelevance(schema, NaiveBayes),
    "thresholds learned online": OnlineThresholds(BinaryRelevance(schema, NaiveBayes)),
}.items():
    stream.restart()
    m = prequential_evaluation(stream, learner).cumulative
    print(f"{name:26s} F1 per label {m.per_label_f1().round(1)}  macro-F1 {m.macro_f1():.1f}  exact match {m.exact_match():.1f}")
print("thresholds:", learner.thresholds)
```

<!-- output -->
```text
0.5 for every label        F1 per label [98.5 92.8 64.3 22. ]  macro-F1 69.4  exact match 81.4
thresholds learned online  F1 per label [98.8 97.1 84.2 43.6]  macro-F1 80.9  exact match 81.5
thresholds: [0.48 0.42 0.31 0.22]
```

It predicts the rare labels more often: more of them found, and more false
alarms. Here macro-F1 goes from 69.4 to 80.9 and exact match stays. On the
real datasets we measured, macro-F1 rose in 16 runs of 20 and exact match
fell in 11, so use it when missing a rare label is the costly mistake.

## From a file

```python
import pandas as pd

from fugaxml.multilabel import multilabel_stream_from_file

table = pd.DataFrame(X[:500], columns=["a", "b", "c", "d", "e"])
for k, name in enumerate(schema.label_names):
    table[name] = Y[:500, k]
table.to_csv("weather.csv", index=False)

from_file = multilabel_stream_from_file("weather.csv", labels=4)     # the last four columns are the labels
print(from_file.get_schema().label_names, from_file.next_instance().y_labels)
```

<!-- output -->
```text
['warm', 'humid', 'storm', 'hail'] [1 1 0 0]
```

More in the [multi-label guide](../multi-label.md): writing your own
learner, delayed labels, foundation models, and what was measured.
