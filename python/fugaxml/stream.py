"""Schemas and streams, mirroring `capymoa.stream`.

Most streams here are in-memory: the file is parsed once (in Rust) into a
float64 matrix, and instances are views of its rows. `CSVChunkStream` and
`IterableStream` read as they go and keep one chunk. Nominal values are
stored as category indices and missing values as NaN.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from . import _core
from .core import Instance, LabeledInstance, MultiLabelInstance, RegressionInstance

# `fugaxml.stream` is a module, but like `capymoa.stream` it has the
# submodules `generator` and `drift`; they live in `_streams/`.
__path__ = [str(Path(__file__).with_name("_streams"))]


class Schema:
    """Describes the features and the target of a stream. `label_values=None`
    makes it a regression schema (numeric target)."""

    def __init__(
        self,
        feature_names: Sequence[str],
        label_values: Sequence[str] | None,
        nominal_attributes: dict[str, Sequence[str]] | None = None,
        target_name: str = "class",
        dataset_name: str = "unnamed",
    ):
        self._features = [str(f) for f in feature_names]
        self._regression = label_values is None
        self._labels = [] if label_values is None else [str(v) for v in label_values]
        self._nominal = {str(k): [str(v) for v in vals] for k, vals in (nominal_attributes or {}).items()}
        self._target = str(target_name)
        self._name = str(dataset_name)
        if len(self._features) == 0:
            raise ValueError("a schema needs at least one feature")
        if len(set(self._features)) != len(self._features):
            raise ValueError("feature names must be unique")
        if not self._regression and len(self._labels) < 2:
            raise ValueError("a classification schema needs at least two class labels")
        unknown = set(self._nominal) - set(self._features)
        if unknown:
            raise ValueError(f"nominal attributes not in the feature list: {sorted(unknown)}")
        if any(len(v) == 0 for v in self._nominal.values()):
            raise ValueError("nominal attributes need at least one value")
        self._label_index = {v: i for i, v in enumerate(self._labels)}

    # -- construction -----------------------------------------------------
    @staticmethod
    def from_custom(
        features: Sequence[str],
        target: str,
        categories: dict[str, Sequence[str]] | None = None,
        name: str = "unnamed",
    ) -> "Schema":
        """Same signature as `capymoa.stream.Schema.from_custom`: `features`
        lists every attribute including the target; `categories` maps each
        nominal attribute (and the target) to its values."""
        categories = dict(categories or {})
        if target not in features:
            raise ValueError(f"target '{target}' must be one of the features")
        # A target without categories is numeric: a regression schema.
        labels = categories.pop(target, None)
        return Schema([f for f in features if f != target], labels, categories, target, name)

    # -- CapyMOA API ------------------------------------------------------
    def get_label_values(self) -> Sequence[str]:
        return list(self._labels)

    def get_label_indexes(self) -> Sequence[int]:
        return list(range(len(self._labels)))

    def get_value_for_index(self, y_index: int | None) -> str | None:
        if y_index is None:
            return None
        return self._labels[y_index]

    def get_index_for_label(self, y: str) -> int:
        return self._label_index[str(y)]

    def get_num_attributes(self) -> int:
        return len(self._features)

    def get_num_nominal_attributes(self) -> int:
        return len(self._nominal)

    def get_num_numeric_attributes(self) -> int:
        return len(self._features) - len(self._nominal)

    def get_nominal_attributes(self) -> dict[str, Sequence[str]]:
        return {f: list(self._nominal[f]) for f in self._features if f in self._nominal}

    def get_numeric_attributes(self) -> Sequence[str]:
        return [f for f in self._features if f not in self._nominal]

    def get_num_classes(self) -> int:
        return len(self._labels)

    def is_regression(self) -> bool:
        return self._regression

    def is_classification(self) -> bool:
        return not self._regression

    def is_multilabel(self) -> bool:
        return False

    def is_y_index_in_range(self, y_index: int) -> bool:
        return 0 <= y_index < len(self._labels)

    def is_compatible_with(self, other: "Schema") -> bool:
        return (
            self._features == other._features
            and self._nominal == other._nominal
            and self._labels == other._labels
            and self._regression == other._regression
        )

    @property
    def dataset_name(self) -> str:
        return self._name

    @property
    def shape(self) -> Sequence[int]:
        return (len(self._features),)

    # -- extras used by the array API --------------------------------------
    @property
    def feature_names(self) -> list[str]:
        return list(self._features)

    @property
    def target_name(self) -> str:
        return self._target

    @property
    def categorical(self) -> list[int]:
        """Per feature: 0 if numeric, else its number of categories (the
        `categorical` argument of the array-API constructors)."""
        return [len(self._nominal.get(f, ())) for f in self._features]

    def __eq__(self, other) -> bool:
        return isinstance(other, Schema) and self.is_compatible_with(other) and self._target == other._target

    def __hash__(self) -> int:
        return hash((tuple(self._features), tuple(self._labels)))

    def __repr__(self) -> str:
        return str(self)

    def __str__(self) -> str:
        lines = [f"@relation {self._name}", ""]
        for f in self._features:
            kind = "{" + ",".join(self._nominal[f]) + "}" if f in self._nominal else "numeric"
            lines.append(f"@attribute {f} {kind}")
        lines.append(f"@attribute {self._target} {{{','.join(self._labels)}}}")
        lines += ["", "@data"]
        return "\n".join(lines)


class MultiLabelSchema(Schema):
    """A schema whose target is a set of labels: each instance has a 0/1
    vector with one position per name in `label_names`, in that order.

    It is neither a classification schema (one class per instance) nor a
    regression one: `is_classification()` and `is_regression()` are both
    False, `is_multilabel()` is True, and `get_num_classes()` raises, so a
    learner written for one class per instance refuses it instead of
    reading it wrongly. `get_num_labels()` is the length of the vector."""

    def __init__(self, feature_names: Sequence[str], label_names: Sequence[str],
                 nominal_attributes: dict[str, Sequence[str]] | None = None, dataset_name: str = "unnamed"):
        names = [str(n) for n in label_names]
        if len(names) < 1 or len(set(names)) != len(names):
            raise ValueError("a multi-label schema needs at least one label, with unique names")
        super().__init__(feature_names, None, nominal_attributes, "labels", dataset_name)
        self._regression = False
        self._label_names = names

    @property
    def label_names(self) -> list[str]:
        return list(self._label_names)

    def get_num_labels(self) -> int:
        return len(self._label_names)

    def get_num_classes(self) -> int:
        raise ValueError("a multi-label schema has labels, not classes: use get_num_labels()")

    def is_classification(self) -> bool:
        return False

    def is_multilabel(self) -> bool:
        return True

    def is_compatible_with(self, other: "Schema") -> bool:
        return isinstance(other, MultiLabelSchema) and self._label_names == other._label_names and super().is_compatible_with(other)

    def check_labels(self, y_labels, allow_unknown: bool = False) -> np.ndarray:
        """`y_labels` as an int64 vector, after checking its length and that it holds only 0 and 1
        (and -1, a label whose value is not known, with `allow_unknown`)."""
        y = np.asarray(y_labels)
        if y.shape != (len(self._label_names),) or not np.isin(y, (0, 1, -1) if allow_unknown else (0, 1)).all():
            raise ValueError(f"a multi-label target is a vector of {len(self._label_names)} values, each 0 or 1")
        return y.astype(np.int64)

    def __hash__(self) -> int:
        return hash((tuple(self._features), tuple(self._label_names)))

    def __str__(self) -> str:
        return super().__str__().replace("@attribute labels {}", "@attribute labels {" + ",".join(self._label_names) + "} multi-label")


class Stream(Iterator[LabeledInstance]):
    """Base class of streams (same protocol as `capymoa.stream.Stream`)."""

    def __iter__(self) -> "Stream":
        return self

    def __next__(self) -> LabeledInstance:
        if self.has_more_instances():
            return self.next_instance()
        raise StopIteration

    def has_more_instances(self) -> bool:
        raise NotImplementedError

    def next_instance(self) -> LabeledInstance:
        raise NotImplementedError

    def get_schema(self) -> Schema:
        raise NotImplementedError

    def get_moa_stream(self):
        """Always None: there is no MOA object behind these streams."""
        return None

    def restart(self) -> None:
        raise NotImplementedError


class _ArrayStream(Stream):
    """A stream backed by a float64 matrix and a uint32 label vector."""

    def __init__(self, X: np.ndarray, y: np.ndarray, schema: Schema):
        self._X = X
        self._y = y
        self._schema = schema
        self._pos = 0
        self._X.setflags(write=False)
        self._y.setflags(write=False)

    def has_more_instances(self) -> bool:
        return self._pos < len(self._y)

    def next_instance(self) -> LabeledInstance:
        i = self._pos
        if i >= len(self._y):
            raise StopIteration("the stream has no more instances")
        self._pos = i + 1
        if self._schema.is_regression():
            return RegressionInstance(self._schema, self._X[i], float(self._y[i]))
        return LabeledInstance(self._schema, self._X[i], int(self._y[i]))

    def get_schema(self) -> Schema:
        return self._schema

    def restart(self) -> None:
        self._pos = 0

    @property
    def position(self) -> int:
        """How many instances have been read: what `seek` takes to come back here."""
        return self._pos

    def seek(self, position: int) -> None:
        if not 0 <= position <= len(self._y):
            raise ValueError(f"position {position} is outside the stream")
        self._pos = int(position)

    def __len__(self) -> int:
        return len(self._y)

    def __str__(self) -> str:
        return f"{type(self).__name__}({self._schema.dataset_name}, {len(self)} instances)"

    def _take(self, max_instances: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Remaining rows (at most `max_instances`) as arrays; advances the
        stream. Used by the fast evaluation path."""
        end = len(self._y) if max_instances is None else min(len(self._y), self._pos + max(0, max_instances))
        X, y = self._X[self._pos:end], self._y[self._pos:end]
        self._pos = end
        return X, y


def _schema_from_info(info: dict, dataset_name: str) -> Schema:
    nominal = {n: c for n, c in zip(info["feature_names"], info["categories"]) if c}
    return Schema(info["feature_names"], info["class_names"], nominal, "class", dataset_name)


class NumpyStream(_ArrayStream):
    """A stream over NumPy arrays (same constructor as CapyMOA's).

    `y` may hold class indices or arbitrary labels; the distinct values, in
    sorted order, become the class labels (as strings).
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dataset_name: str = "No_Name",
        feature_names: Sequence[str] | None = None,
        target_name: str | None = None,
        target_type: str = "categorical",
    ):
        if target_type not in ("categorical", "numeric"):
            raise ValueError("target_type must be 'categorical' or 'numeric'")
        # Always a private copy: the stream freezes its buffer and must
        # never freeze (or be changed through) the caller's array.
        X = np.array(X, dtype=np.float64, order="C")
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError(f"y must have shape ({len(X)},), got {y.shape}")
        if target_type == "numeric":
            y = np.array(y, dtype=np.float64)
            if not np.isfinite(y).all():
                raise ValueError("regression targets must be finite")
            if feature_names is None:
                feature_names = [f"attrib_{i}" for i in range(X.shape[1])]
            if len(feature_names) != X.shape[1]:
                raise ValueError(f"expected {X.shape[1]} feature names, got {len(feature_names)}")
            super().__init__(X, y, Schema(feature_names, None, None, target_name or "target", dataset_name))
            return
        labels, y_index = np.unique(y, return_inverse=True)
        if len(labels) < 2:
            raise ValueError("y must contain at least two distinct classes")
        if feature_names is None:
            feature_names = [f"attrib_{i}" for i in range(X.shape[1])]
        if len(feature_names) != X.shape[1]:
            raise ValueError(f"expected {X.shape[1]} feature names, got {len(feature_names)}")
        schema = Schema(feature_names, [str(v) for v in labels.tolist()], None, target_name or "target", dataset_name)
        super().__init__(X, y_index.astype(np.uint32), schema)


class MultiLabelNumpyStream(_ArrayStream):
    """A stream of multi-label instances over arrays: `X` is
    `(instances, features)` and `Y` is `(instances, labels)` of 0 and 1."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, dataset_name: str = "No_Name",
                 feature_names: Sequence[str] | None = None, label_names: Sequence[str] | None = None):
        X = np.array(X, dtype=np.float64, order="C")
        Y = np.array(Y)
        if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y):
            raise ValueError(f"X must be (instances, features) and Y (instances, labels); got {X.shape} and {Y.shape}")
        if not np.isin(Y, (0, 1)).all():
            raise ValueError("Y must hold only 0 and 1")
        schema = MultiLabelSchema(feature_names or [f"attrib_{i}" for i in range(X.shape[1])],
                                  label_names or [f"label_{i}" for i in range(Y.shape[1])], None, dataset_name)
        if len(schema.feature_names) != X.shape[1] or schema.get_num_labels() != Y.shape[1]:
            raise ValueError("feature_names and label_names must match the columns of X and Y")
        super().__init__(X, Y.astype(np.int64), schema)

    def next_instance(self) -> MultiLabelInstance:
        i = self._pos
        if i >= len(self._y):
            raise StopIteration("the stream has no more instances")
        self._pos = i + 1
        return MultiLabelInstance(self._schema, self._X[i], self._y[i])


class ARFFStream(_ArrayStream):
    """A stream read from a dense ARFF file whose last attribute is the class."""

    def __init__(self, path: str | Path, CLI: str | None = None, class_index: int = -1, dataset_name: str | None = None):
        if CLI is not None:
            raise NotImplementedError("MOA CLI strings are not supported")
        if class_index != -1:
            raise NotImplementedError("ARFF files must have the class as their last attribute")
        X, y, info = _core.read_arff(str(path))
        super().__init__(X, y, _schema_from_info(info, dataset_name or Path(path).stem))


class CSVStream(_ArrayStream):
    """A stream read from a CSV file with a header row.

    Columns whose values are all numbers are numeric, the rest are nominal;
    `nominal` forces columns (names or positions) to be nominal.
    """

    def __init__(
        self,
        path: str | Path,
        dataset_name: str | None = None,
        class_index: int = -1,
        nominal: Sequence[str | int] | None = None,
        delimiter: str = ",",
    ):
        positions = None
        if nominal:
            with open(path) as f:
                header = [h.strip().strip("'\"") for h in f.readline().rstrip("\r\n").split(delimiter)]
            positions = [header.index(c) if isinstance(c, str) else int(c) for c in nominal]
        X, y, info = _core.read_csv(str(path), class_index=class_index, nominal=positions, delimiter=delimiter)
        super().__init__(X, y, _schema_from_info(info, dataset_name or Path(path).stem))


def stream_from_file(
    path_to_csv_or_arff: str | Path,
    dataset_name: str = "NoName",
    class_index: int = -1,
    target_type: str | None = None,
) -> Stream:
    """Create a stream from a `.csv` or `.arff` file (as in CapyMOA)."""
    if target_type not in (None, "categorical"):
        raise NotImplementedError("only categorical targets (classification) are supported")
    path = Path(path_to_csv_or_arff)
    if path.suffix.lower() == ".arff":
        return ARFFStream(path, class_index=class_index, dataset_name=dataset_name)
    if path.suffix.lower() == ".csv":
        return CSVStream(path, dataset_name=dataset_name, class_index=class_index)
    raise ValueError(f"unsupported file type '{path.suffix}': expected .arff or .csv")


class IterableStream(Stream):
    """A stream over any iterable, read once and never held in memory: a
    generator, a database cursor, a queue consumer, the batches of a
    Parquet file.

    `source` yields instances, or `(x, y)` pairs, or `(X, y)` chunks with one
    row per instance. `y` follows the schema, which is given and does not
    depend on what has been read: a class index or a class label, a number
    for regression, a 0/1 vector for a multi-label schema.

    `restart()` starts again only if the source can be iterated again (a
    list, an object with `__iter__`); a generator or an iterator cannot, and
    restarting it after reading raises. `prequential_evaluation` restarts
    the stream by default, which is harmless before anything is read."""

    def __init__(self, schema: Schema, source):
        self._schema, self._source = schema, source
        self._iterator, self._buffer, self._read, self._position = self._open(), deque(), False, 0
        self._once = self._iterator is source

    def _open(self):
        return iter(self._source)

    def _one(self, x: np.ndarray, y):
        schema = self._schema
        if x.shape != (schema.get_num_attributes(),):
            raise ValueError(f"an instance has {schema.get_num_attributes()} values, not shape {x.shape}")
        if schema.is_multilabel():
            return MultiLabelInstance(schema, x, schema.check_labels(y))
        if schema.is_regression():
            return RegressionInstance(schema, x, float(y))
        index = schema._label_index.get(str(y)) if isinstance(y, (str, np.str_)) else int(y)
        if index is None or not schema.is_y_index_in_range(index):
            raise ValueError(f"{y!r} is not a class of the schema")
        return LabeledInstance(schema, x, index)

    def _fill(self) -> bool:
        while not self._buffer:
            try:
                item = next(self._iterator)
            except StopIteration:
                return False
            self._read = True
            if isinstance(item, Instance):
                self._buffer.append(item)
                continue
            x, y = item
            x = np.asarray(x, dtype=np.float64)
            if x.ndim == 2:
                if len(x) != len(y):
                    raise ValueError(f"a chunk has {len(x)} rows and {len(y)} targets")
                self._buffer.extend(self._one(row, target) for row, target in zip(x, y))
            else:
                self._buffer.append(self._one(x, y))
        return True

    def has_more_instances(self) -> bool:
        return self._fill()

    def next_instance(self):
        if not self._fill():
            raise StopIteration("the stream has no more instances")
        self._position += 1
        return self._buffer.popleft()

    @property
    def position(self) -> int:
        """How many instances have been read: what `seek` takes to come back here."""
        return self._position

    def seek(self, position: int) -> None:
        """Moves to where `position` instances have been read, by reading
        and discarding (a source has no index). Going back restarts the
        source, which one that can be read only once refuses."""
        if position < self._position:
            self.restart()
        while self._position < position:
            self.next_instance()

    def get_schema(self) -> Schema:
        return self._schema

    def restart(self) -> None:
        if not self._read:
            return
        if self._once:
            raise ValueError("this stream reads its source once and has already read from it: it cannot restart")
        self._iterator, self._read, self._position = self._open(), False, 0
        self._buffer.clear()

    def __str__(self) -> str:
        return f"IterableStream({self._schema.dataset_name})"


class CSVChunkStream(IterableStream):
    """A CSV file with a header row, read `chunk_size` rows at a time, so
    that a file larger than memory can be evaluated.

    The schema is given, not inferred: its feature names and its target name
    are looked up in the header (other columns of the file are skipped),
    nominal values and class labels are encoded by their position in the
    schema, and a numeric target is read for a regression schema. The
    encoding is therefore the same in every chunk, also in a chunk where
    only one class appears. Empty cells, `?`, `NA` and `NaN` are missing
    values. A nominal value that the schema does not list is read as
    missing with `unknown="missing"` and raises with `unknown="error"`; a
    class that the schema does not list always raises.

    It restarts by opening the file again. Multi-label schemas are not read."""

    def __init__(self, path: str | Path, schema: Schema, chunk_size: int = 10_000, delimiter: str = ",", unknown: str = "missing"):
        if schema.is_multilabel():
            raise ValueError("CSVChunkStream reads one target column; for multi-label data use multilabel_stream_from_file")
        if chunk_size < 1 or unknown not in ("missing", "error"):
            raise ValueError("chunk_size must be at least 1 and unknown 'missing' or 'error'")
        self._path, self._chunk_size, self._delimiter, self._unknown = str(path), int(chunk_size), delimiter, unknown
        self._schema = schema
        super().__init__(schema, None)

    def _open(self):  # the chunks of the file, from its start
        schema, nominal = self._schema, self._schema.get_nominal_attributes()
        # opened here, not at the first read: a missing file or column is reported when the stream is made
        reader = _core.CsvChunks(self._path, [(name, nominal.get(name)) for name in schema.feature_names], schema.target_name,
                                 None if schema.is_regression() else schema.get_label_values(), self._delimiter, self._unknown == "missing")
        return self._chunks(reader)

    def _chunks(self, reader):
        while True:
            X, y = reader.next_chunk(self._chunk_size)
            if not len(y):
                return
            yield X, y

    def __str__(self) -> str:
        return f"CSVChunkStream({self._path})"


__all__ = ["Schema", "MultiLabelSchema", "Stream", "NumpyStream", "MultiLabelNumpyStream", "ARFFStream", "CSVStream", "IterableStream",
           "CSVChunkStream", "stream_from_file"]
