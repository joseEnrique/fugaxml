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

    def _label_order(self) -> list[int]:
        return list(range(self.schema.get_num_labels()))

    def predict_proba(self, instance) -> np.ndarray:
        """The probability of each label, in the order of the schema."""
        out = np.zeros(self.schema.get_num_labels())
        x = np.asarray(instance.x, dtype=np.float64)
        for position, label in enumerate(self._order):
            proba = self.learners[position].predict_proba(LabeledInstance(self._schemas[position], x, 0))
            if proba is not None and len(proba) > 1 and np.sum(proba) > 0:
                out[label] = proba[1] / np.sum(proba)
            if self._chain:  # the next classifier reads this prediction, as it will not know the true label
                x = np.append(x, float(out[label] >= 0.5))
        return out

    def predict(self, instance) -> np.ndarray:
        return (self.predict_proba(instance) >= 0.5).astype(np.int64)

    def train(self, instance) -> None:
        x = np.asarray(instance.x, dtype=np.float64)
        for position, label in enumerate(self._order):
            y = int(instance.y_labels[label])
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

    def predict_proba(self, instance) -> np.ndarray:
        return np.mean([chain.predict(instance) for chain in self.chains], axis=0)

    def predict(self, instance) -> np.ndarray:
        return (self.predict_proba(instance) >= 0.5).astype(np.int64)

    def train(self, instance) -> None:
        for chain, times in zip(self.chains, self._rng.poisson(1.0, len(self.chains))):
            for _ in range(times):
                chain.train(instance)

    def __str__(self) -> str:
        return f"EnsembleOfChains({len(self.chains)} x {self.chains[0].learners[0]})"


# -- files -------------------------------------------------------------------------------
def _split(line: str) -> list[str]:
    """The fields of an ARFF line: separated by commas, optionally quoted."""
    fields, current, quote = [], [], None
    for ch in line:
        if quote:
            if ch == quote:
                quote = None
            else:
                current.append(ch)
        elif ch in "'\"":
            quote = ch
        elif ch == ",":
            fields.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    fields.append("".join(current).strip())
    return fields


def _read_arff(path: Path):
    """Names, nominal values (None for numeric) and a float matrix of a dense or sparse ARFF file."""
    names, values, rows, in_data = [], [], [], False
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("%"):
                continue
            lower = line.lower()
            if not in_data:
                if lower.startswith("@attribute"):
                    rest = line[len("@attribute"):].strip()
                    if rest[0] in "'\"":
                        end = rest.index(rest[0], 1)
                        name, kind = rest[1:end], rest[end + 1:].strip()
                    else:
                        name, _, kind = rest.partition(" ") if " " in rest else rest.partition("\t")
                        kind = kind.strip()
                    names.append(name.strip())
                    values.append(_split(kind[1:kind.rindex("}")]) if kind.startswith("{") else None)
                    if values[-1] is None and kind.lower().split()[0] not in ("numeric", "real", "integer"):
                        raise ValueError(f"{path.name}: attribute '{name}' has type '{kind}'; only numeric and nominal attributes are read")
                elif lower.startswith("@data"):
                    in_data = True
                continue
            row = np.zeros(len(names))
            if line.startswith("{"):  # sparse: {index value, index value}; what is not listed is the first value (0)
                pairs = [p.split(None, 1) for p in _split(line.strip("{}")) if p]
            else:
                fields = _split(line)
                if len(fields) != len(names):
                    raise ValueError(f"{path.name}: a row has {len(fields)} values for {len(names)} attributes")
                pairs = list(enumerate(fields))
            for index, value in pairs:
                index, value = int(index), value.strip().strip("'\"")
                if value == "?":
                    row[index] = np.nan
                elif values[index] is None:
                    row[index] = float(value)
                else:
                    row[index] = values[index].index(value)
            rows.append(row)
    return names, values, np.array(rows).reshape(len(rows), len(names))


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
        names, values, data = _read_arff(path)
    elif suffix == ".csv":
        with open(path, encoding="utf-8") as f:
            names = [h.strip().strip("'\"") for h in f.readline().rstrip("\r\n").split(",")]
        data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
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


__all__ = ["BinaryRelevance", "ClassifierChain", "EnsembleOfChains", "multilabel_stream_from_file"]
