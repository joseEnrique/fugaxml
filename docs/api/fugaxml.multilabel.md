# `fugaxml.multilabel`

Multi-label learners built from the classifiers of the library, and a
reader for multi-label files (docs/multi-label.md).

## `BinaryRelevance`

```python
BinaryRelevance(schema, base: Callable)
```

One binary classifier per label, each trained on "has this label or not".

`base` is a classifier class, or a function from a schema to a
classifier (`lambda schema: HoeffdingTree(schema, grace_period=50)`).
`predict` returns a 0/1 vector; a label is 1 when its probability
reaches 0.5. Before a label's classifier can answer, the label is 0.

| Method | What it does |
|---|---|
| `predict(instance) -> np.ndarray` | The predicted labels as a 0/1 vector: 1 where `predict_proba` is at least 0.5. |
| `predict_proba(instance) -> np.ndarray` | The probability of each label, in the order of the schema. |
| `train(instance) -> None` | Train the classifier of each label on the instance. A label that is not known (below 0) is skipped; in a chain that raises ValueError, as each classifier reads the labels before it. |

## `ClassifierChain`

```python
ClassifierChain(schema, base: Callable, order: Sequence[int] | None = None, seed: int | None = None)
```

A chain of binary classifiers: the classifier of each label also reads
the labels before it in `order` (the true ones when training, its own
predictions when predicting).

`order` is a permutation of the label positions; the default is the
order of the schema. `seed` draws a random order instead.

| Method | What it does |
|---|---|
| `predict(instance) -> np.ndarray` | The predicted labels as a 0/1 vector: 1 where `predict_proba` is at least 0.5. |
| `predict_proba(instance) -> np.ndarray` | The probability of each label, in the order of the schema. |
| `train(instance) -> None` | Train the classifier of each label on the instance. A label that is not known (below 0) is skipped; in a chain that raises ValueError, as each classifier reads the labels before it. |

## `EnsembleOfChains`

```python
EnsembleOfChains(schema, base: Callable, n_chains: int = 10, seed: int = 1)
```

Several classifier chains, each with its own random order of the
labels and its own sample of the stream, voting (Read et al., 2011;
made online with the bagging of Oza and Russell: a chain learns an
instance k times, k drawn from a Poisson distribution of mean 1).

`predict_proba` is the mean of the chains' 0/1 answers for each label;
a label is predicted when at least half of the chains predict it.

| Method | What it does |
|---|---|
| `predict(instance) -> np.ndarray` | The predicted labels as a 0/1 vector: 1 where at least half of the chains predict the label. |
| `predict_proba(instance) -> np.ndarray` | For each label, the fraction of the chains that predict it. |
| `train(instance) -> None` | Each chain learns the instance k times, k drawn from a Poisson distribution of mean 1. ValueError if a feature is infinite (use NaN for a missing value). |

## `OnlineThresholds`

```python
OnlineThresholds(learner, bins: int = 100, decay: float = 1.0, min_positives: int = 5)
```

A multi-label learner with one decision threshold per label, learned
on the stream, in place of 0.5 for all.

    learner = OnlineThresholds(BinaryRelevance(schema, NaiveBayes))

It wraps any multi-label learner with `predict_proba` (those of this
module and the foundation learners). Before the wrapped learner trains
on an instance, the probabilities it gave for that instance are counted
with the true labels; each label then uses the threshold that gives it
the best F1 on those counts (`bins` candidate thresholds). A label keeps
0.5 until it has been seen `min_positives` times. With `decay` below 1,
older instances count less (every count is multiplied by `decay` at
every instance, the count of times a label was seen too), for streams
that change.

When the label does not come right after the prediction (delayed
labels, evaluation in blocks), the probabilities must be the ones given
at the time: `predict_with_context(instance)` returns them as the
context, and `train(instance, context=...)` counts them.
`DelayedLabels` and `prequential_evaluation` do this. Called without a
context, `train` uses the probabilities the learner gives at that
moment (those of the `predict` just before, if it was for this
instance).

Rare labels are what it is for: a learner seldom gives them a
probability of 0.5, so with one threshold for all they are never
predicted. It raises their recall and lowers their precision.

| Method | What it does |
|---|---|
| `predict(instance) -> np.ndarray` | The predicted labels as a 0/1 vector: each probability compared with the threshold of its label. |
| `predict_proba(instance) -> np.ndarray` | The wrapped learner's probability of each label; kept so that a `train` on the same instance counts these probabilities. |
| `predict_with_context(instance)` | The prediction, and the probabilities behind it as the context to give back to `train`. |
| `train(instance, context=None) -> None` | Count the probabilities given for the instance against its true labels, which moves the thresholds, then train the wrapped learner. The probabilities are those of `context` if given, otherwise those of the `predict` just made for this instance, otherwise what the learner says now. |

## `multilabel_stream_from_file`

```python
multilabel_stream_from_file(path: str | Path, labels: int | Sequence[str], dataset_name: str | None = None) -> MultiLabelNumpyStream
```

A multi-label stream from a `.arff` file (dense or sparse, as
distributed by MULAN and MEKA) or a `.csv` file with a header row.

`labels` says which columns are the labels: a list of column names, or
a number: `n` for the last `n` columns, `-n` for the first `n`. Label
columns must hold 0 and 1 (in ARFF, nominal `{0,1}` or numeric). The
other columns are the features: numeric, or nominal in ARFF (read as the
position of each value). The whole file is read into memory.
