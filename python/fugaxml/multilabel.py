"""Multi-label learners built from the classifiers of the library, and a
reader for multi-label files (docs/multi-label.md).

`BinaryRelevance` keeps one binary classifier per label. `ClassifierChain`
does the same, but each classifier also sees the labels before it in the
chain, so it can use the dependence between labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import _core
from .classifier import Classifier
from .core import LabeledInstance
from .stream import MultiLabelNumpyStream, Schema


class BinaryRelevance:
    """One binary classifier per label, each trained on "has this label or not".

    `base` is a classifier class, or a function from a schema to a
    classifier (`lambda schema: HoeffdingTree(schema, grace_period=50)`).
    `predict` returns a 0/1 vector; a label is 1 when its probability
    reaches 0.5. Before a label's classifier can answer, the label is 0.
    """

    _chain = False

    def __init__(self, schema, base: Callable):
        if not schema.is_multilabel():
            raise ValueError("BinaryRelevance and ClassifierChain need a multi-label schema (see MultiLabelSchema)")
        self.schema = schema
        self._order = self._label_order()
        names, nominal = list(schema.feature_names), schema.get_nominal_attributes()
        self._schemas, self.learners = [], []
        for position, label in enumerate(self._order):
            name = schema.label_names[label]
            # in a chain, the classifier at `position` also reads the labels before it, as 0/1 features
            extra = [f"label:{schema.label_names[k]}" for k in self._order[:position]] if self._chain else []
            binary = Schema(names + extra, ["0", "1"], {**nominal, **{e: ["0", "1"] for e in extra}}, name, schema.dataset_name)
            self._schemas.append(binary)
            self.learners.append(base(binary))
        self._bind()

    def _bind(self) -> None:
        """The loop over the labels runs in the Rust core when every classifier is one of the library's own."""
        own = all(isinstance(l, Classifier) and type(l).train is Classifier.train and type(l).predict_proba is Classifier.predict_proba
                  for l in self.learners)
        self._native = _core.LabelChain([l.native for l in self.learners], self._order, self._chain, self.schema.get_num_attributes()) if own else None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_native"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._bind()

    def _label_order(self) -> list[int]:
        return list(range(self.schema.get_num_labels()))

    def predict_proba(self, instance) -> np.ndarray:
        """The probability of each label, in the order of the schema."""
        x = np.asarray(instance.x, dtype=np.float64)
        if self._native is not None:
            return self._native.predict_proba(x)
        out = np.zeros(self.schema.get_num_labels())
        for position, label in enumerate(self._order):
            proba = self.learners[position].predict_proba(LabeledInstance(self._schemas[position], x, 0))
            if proba is not None and len(proba) > 1 and np.sum(proba) > 0:
                out[label] = proba[1] / np.sum(proba)
            if self._chain:  # the next classifier reads this prediction, as it will not know the true label
                x = np.append(x, float(out[label] >= 0.5))
        return out

    def predict(self, instance) -> np.ndarray:
        """The predicted labels as a 0/1 vector: 1 where `predict_proba` is at least 0.5."""
        return (self.predict_proba(instance) >= 0.5).astype(np.int64)

    @property
    def accepts_unknown_labels(self) -> bool:
        """Whether `train` takes targets with -1 for labels that are not known (their classifiers are left alone).
        A chain does not: each of its classifiers reads the labels before it."""
        return not self._chain

    def train(self, instance) -> None:
        """Train the classifier of each label on the instance. A label that is not known (below 0) is
        skipped; in a chain that raises ValueError, as each classifier reads the labels before it."""
        x = np.asarray(instance.x, dtype=np.float64)
        unknown = np.asarray(instance.y_labels) < 0
        if unknown.any() and self._chain:
            raise ValueError("a classifier chain needs every label of an instance; BinaryRelevance learns from the ones that are known")
        if self._native is not None and not unknown.any():
            return self._native.learn(x, np.ascontiguousarray(instance.y_labels, dtype=np.int64))
        for position, label in enumerate(self._order):
            y = int(instance.y_labels[label])
            if y < 0:
                continue
            self.learners[position].train(LabeledInstance(self._schemas[position], x, y))
            if self._chain:  # trained on the true labels before it
                x = np.append(x, float(y))

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.learners[0]})"


class ClassifierChain(BinaryRelevance):
    """A chain of binary classifiers: the classifier of each label also reads
    the labels before it in `order` (the true ones when training, its own
    predictions when predicting).

    `order` is a permutation of the label positions; the default is the
    order of the schema. `seed` draws a random order instead.
    """

    _chain = True

    def __init__(self, schema, base: Callable, order: Sequence[int] | None = None, seed: int | None = None):
        if order is not None and seed is not None:
            raise ValueError("give order or seed, not both")
        self._given = None if order is None else [int(k) for k in order]
        self._seed = seed
        super().__init__(schema, base)

    def _label_order(self) -> list[int]:
        n = self.schema.get_num_labels()
        if self._given is not None:
            if sorted(self._given) != list(range(n)):
                raise ValueError(f"order must be a permutation of 0..{n - 1}")
            return self._given
        return list(range(n)) if self._seed is None else [int(k) for k in np.random.default_rng(self._seed).permutation(n)]

    @property
    def order(self) -> list[int]:
        return list(self._order)


class EnsembleOfChains:
    """Several classifier chains, each with its own random order of the
    labels and its own sample of the stream, voting (Read et al., 2011;
    made online with the bagging of Oza and Russell: a chain learns an
    instance k times, k drawn from a Poisson distribution of mean 1).

    `predict_proba` is the mean of the chains' 0/1 answers for each label;
    a label is predicted when at least half of the chains predict it.
    """

    def __init__(self, schema, base: Callable, n_chains: int = 10, seed: int = 1):
        if n_chains < 1:
            raise ValueError("n_chains must be at least 1")
        self.schema = schema
        self.chains = [ClassifierChain(schema, base, seed=seed + i) for i in range(n_chains)]
        self._rng = np.random.default_rng(seed)
        self._bind()

    def _bind(self) -> None:
        """The loops over the chains run in the Rust core when every chain does."""
        own = all(chain._native is not None for chain in self.chains)
        self._native = _core.ChainEnsemble([chain._native for chain in self.chains]) if own else None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_native"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._bind()

    def predict_proba(self, instance) -> np.ndarray:
        """For each label, the fraction of the chains that predict it."""
        if self._native is not None:
            return self._native.predict_proba(np.asarray(instance.x, dtype=np.float64))
        return np.mean([chain.predict(instance) for chain in self.chains], axis=0)

    def predict(self, instance) -> np.ndarray:
        """The predicted labels as a 0/1 vector: 1 where at least half of the chains predict the label."""
        return (self.predict_proba(instance) >= 0.5).astype(np.int64)

    def train(self, instance) -> None:
        """Each chain learns the instance k times, k drawn from a Poisson distribution of mean 1. ValueError
        if a feature is infinite (use NaN for a missing value)."""
        infinite = np.flatnonzero(np.isinf(np.asarray(instance.x, dtype=np.float64)))
        if len(infinite):  # refused before the draw: a refused instance must not change the numbers that follow
            raise ValueError(f"feature {infinite[0]} at row 0 is infinite; use NaN for a missing value")
        times = self._rng.poisson(1.0, len(self.chains))  # drawn here in both paths, so that they stay the same numbers
        if self._native is not None:
            return self._native.learn(np.asarray(instance.x, dtype=np.float64), np.ascontiguousarray(instance.y_labels, dtype=np.int64), times.astype(np.int64))
        for chain, times in zip(self.chains, times):
            for _ in range(times):
                chain.train(instance)

    def __str__(self) -> str:
        return f"EnsembleOfChains({len(self.chains)} x {self.chains[0].learners[0]})"


class OnlineThresholds:
    """A multi-label learner with one decision threshold per label, learned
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
    predicted. It raises their recall and lowers their precision."""

    def __init__(self, learner, bins: int = 100, decay: float = 1.0, min_positives: int = 5):
        if not learner.schema.is_multilabel():
            raise ValueError("OnlineThresholds needs a learner with a multi-label schema")
        self.learner, self.schema = learner, learner.schema
        self._native = _core.LabelThresholds(self.schema.get_num_labels(), bins, decay, float(min_positives))  # counts and search in the Rust core
        self._last = None

    @property
    def thresholds(self) -> np.ndarray:
        return self._native.thresholds

    def predict_proba(self, instance) -> np.ndarray:
        """The wrapped learner's probability of each label; kept so that a `train` on the same instance
        counts these probabilities."""
        proba = np.ascontiguousarray(self.learner.predict_proba(instance), dtype=np.float64)
        self._last = (instance, proba)
        return proba

    def predict(self, instance) -> np.ndarray:
        """The predicted labels as a 0/1 vector: each probability compared with the threshold of its label."""
        return self._native.predict(self.predict_proba(instance))

    @property
    def accepts_unknown_labels(self) -> bool:
        return getattr(self.learner, "accepts_unknown_labels", False)

    def predict_with_context(self, instance):
        """The prediction, and the probabilities behind it as the context to give back to `train`."""
        proba = np.ascontiguousarray(self.learner.predict_proba(instance), dtype=np.float64)
        return self._native.predict(proba), proba

    def train(self, instance, context=None) -> None:
        """Count the probabilities given for the instance against its true labels, which moves the
        thresholds, then train the wrapped learner. The probabilities are those of `context` if given, otherwise
        those of the `predict` just made for this instance, otherwise what the learner says now."""
        # The probabilities given before learning this instance: the context if the caller kept it,
        # else those just computed by predict for this instance, else what the learner says now.
        if context is not None:
            proba = context
        else:
            proba = self._last[1] if self._last is not None and self._last[0] is instance else self.predict_proba(instance)
        self._last = None
        self._native.update(proba, np.ascontiguousarray(instance.y_labels, dtype=np.int64))
        self.learner.train(instance)

    def __getstate__(self):
        return {**self.__dict__, "_last": None}

    def __str__(self) -> str:
        return f"OnlineThresholds({self.learner})"


# -- files -------------------------------------------------------------------------------
def multilabel_stream_from_file(path: str | Path, labels: int | Sequence[str], dataset_name: str | None = None) -> MultiLabelNumpyStream:
    """A multi-label stream from a `.arff` file (dense or sparse, as
    distributed by MULAN and MEKA) or a `.csv` file with a header row.

    `labels` says which columns are the labels: a list of column names, or
    a number: `n` for the last `n` columns, `-n` for the first `n`. Label
    columns must hold 0 and 1 (in ARFF, nominal `{0,1}` or numeric). The
    other columns are the features: numeric, or nominal in ARFF (read as the
    position of each value). The whole file is read into memory.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".arff":
        names, values, data = _core.read_arff_table(str(path))  # parsed in the Rust core
        values = [v or None for v in values]
    elif suffix == ".csv":
        names, data = _core.read_csv_table(str(path))  # parsed in the Rust core
        values = [None] * len(names)
    else:
        raise ValueError(f"unsupported file type '{path.suffix}': expected .arff or .csv")
    if isinstance(labels, (int, np.integer)):
        n = abs(int(labels))
        if not 0 < n < len(names):
            raise ValueError(f"labels={labels}: the file has {len(names)} columns, and at least one must be a feature")
        columns = list(range(len(names) - n, len(names))) if labels > 0 else list(range(n))
    else:
        missing = [name for name in labels if name not in names]
        if missing or len(labels) == 0:
            raise ValueError(f"label columns not in the file: {missing}")
        columns = [names.index(name) for name in labels]
    for c in columns:
        if values[c] is not None:
            if sorted(values[c]) != ["0", "1"]:
                raise ValueError(f"label column '{names[c]}' has values {values[c]}; labels must be 0 and 1")
            data[:, c] = np.array([float(v) for v in values[c]])[data[:, c].astype(int)]
    features = [c for c in range(len(names)) if c not in set(columns)]
    stream = MultiLabelNumpyStream(data[:, features], data[:, columns], dataset_name or path.stem,
                                   [names[c] for c in features], [names[c] for c in columns])
    stream.get_schema()._nominal = {names[c]: values[c] for c in features if values[c] is not None}
    return stream


__all__ = ["BinaryRelevance", "ClassifierChain", "EnsembleOfChains", "OnlineThresholds", "multilabel_stream_from_file"]
