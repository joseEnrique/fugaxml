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
        """The class labels, in the order of their indexes (empty for regression)."""
        return list(self._labels)

    def get_label_indexes(self) -> Sequence[int]:
        """The class indexes: 0 to the number of classes minus one."""
        return list(range(len(self._labels)))

    def get_value_for_index(self, y_index: int | None) -> str | None:
        """The label of class index `y_index`; None for None."""
        if y_index is None:
            return None
        return self._labels[y_index]

    def get_index_for_label(self, y: str) -> int:
        """The class index of label `y` (compared as a string); KeyError if the schema has no such label."""
        return self._label_index[str(y)]

    def get_num_attributes(self) -> int:
        """Number of features (the target is not counted)."""
        return len(self._features)

    def get_num_nominal_attributes(self) -> int:
        """Number of nominal (categorical) features."""
        return len(self._nominal)

    def get_num_numeric_attributes(self) -> int:
        """Number of numeric features."""
        return len(self._features) - len(self._nominal)

    def get_nominal_attributes(self) -> dict[str, Sequence[str]]:
        """The nominal features, in column order: name -> list of its values."""
        return {f: list(self._nominal[f]) for f in self._features if f in self._nominal}

    def get_numeric_attributes(self) -> Sequence[str]:
        """Names of the numeric features, in column order."""
        return [f for f in self._features if f not in self._nominal]

    def get_num_classes(self) -> int:
        """Number of classes (0 for regression)."""
        return len(self._labels)

    def is_regression(self) -> bool:
        """True if the target is a number."""
        return self._regression

    def is_classification(self) -> bool:
        """True if the target is a class."""
        return not self._regression

    def is_multilabel(self) -> bool:
        """False: an instance of this schema has one target (`MultiLabelSchema` answers True)."""
        return False

    def is_y_index_in_range(self, y_index: int) -> bool:
        """True if `y_index` is the index of one of the classes."""
        return 0 <= y_index < len(self._labels)

    def is_compatible_with(self, other: "Schema") -> bool:
        """True if `other` has the same features, nominal values, labels and kind of target."""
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
        """Number of labels of each instance."""
        return len(self._label_names)

    def get_num_classes(self) -> int:
        """Raises ValueError: a multi-label schema has labels, not classes (use `get_num_labels()`)."""
        raise ValueError("a multi-label schema has labels, not classes: use get_num_labels()")

    def is_classification(self) -> bool:
        """False: the target is a vector of labels, not one class."""
        return False

    def is_multilabel(self) -> bool:
        """True."""
        return True

    def is_compatible_with(self, other: "Schema") -> bool:
        """True if `other` is a multi-label schema with the same features and the same label names."""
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
        """True while `next_instance()` has an instance to give. Subclasses implement it."""
        raise NotImplementedError

    def next_instance(self) -> LabeledInstance:
        """The next instance of the stream. Subclasses implement it."""
        raise NotImplementedError

    def get_schema(self) -> Schema:
        """The schema of the instances. Subclasses implement it."""
        raise NotImplementedError

    def get_moa_stream(self):
        """Always None: there is no MOA object behind these streams."""
        return None

    def restart(self) -> None:
        """Go back to the first instance. Subclasses implement it."""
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
        """True while there are rows left to read."""
        return self._pos < len(self._y)

    def next_instance(self) -> LabeledInstance:
        """The next row as a `LabeledInstance`, or a `RegressionInstance` if the schema is of regression.
        Raises StopIteration at the end."""
        i = self._pos
        if i >= len(self._y):
            raise StopIteration("the stream has no more instances")
        self._pos = i + 1
        if self._schema.is_regression():
            return RegressionInstance(self._schema, self._X[i], float(self._y[i]))
        return LabeledInstance(self._schema, self._X[i], int(self._y[i]))

    def get_schema(self) -> Schema:
        """The schema of the instances."""
        return self._schema

    def restart(self) -> None:
        """Go back to the first row."""
        self._pos = 0

    @property
    def position(self) -> int:
        """How many instances have been read: what `seek` takes to come back here."""
        return self._pos

    def seek(self, position: int) -> None:
        """Make row `position` the next one to read (the number of rows is allowed: the end). ValueError
        outside that range."""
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
        """The next row as a `MultiLabelInstance`. Raises StopIteration at the end."""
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
        """True if there is another instance; finding out may read the next piece of the source."""
        return self._fill()

    def next_instance(self):
        """The next instance. Raises StopIteration when the source is exhausted."""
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
        """The schema given at construction."""
        return self._schema

    def restart(self) -> None:
        """Read the source again from the start. Nothing to do if nothing was read yet; ValueError if the
        source can be read only once and reading has begun."""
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


# -- tables: Arrow, Parquet, pandas, Polars ----------------------------------------------------------------------
#
# One encoding for the four: a numeric column becomes float64 with NaN for a missing value, a nominal column the
# position of each value among the categories of the schema, and the target what the schema says. A value of a
# nominal column that the schema does not declare is a missing value with `unknown="missing"` and an error with
# `unknown="error"`, as in `CSVChunkStream`; a class that the schema does not declare is always an error. Each
# library gives two functions: `column(table, name, values)`, the encoded column (`values` None for a numeric
# one), with what was unknown; and `distinct(table, name)`, None for a numeric column or its values as strings.


def _import(package: str, what: str):
    import importlib
    try:
        return importlib.import_module(package)
    except ImportError as error:
        raise ImportError(f"{what} needs {package.split('.')[0]}, which FugaxML does not install: pip install {package.split('.')[0]}") from error


def _arrow_column(table, name, values):
    pa, pc = _import("pyarrow", "this stream"), _import("pyarrow.compute", "this stream")
    column = table.column(name)
    if values is None:
        return column.cast(pa.float64()).to_numpy(zero_copy_only=False), None
    text = column.cast(pa.string())
    index = pc.index_in(text, value_set=pa.array(values, pa.string()))
    strange = pc.filter(text, pc.and_(pc.is_null(index), pc.is_valid(text)))
    return index.cast(pa.float64()).to_numpy(zero_copy_only=False), (strange[0].as_py() if len(strange) else None)


def _arrow_distinct(table, name):
    pa, pc = _import("pyarrow", "this stream"), _import("pyarrow.compute", "this stream")
    column = table.column(name)
    kind = column.type.value_type if pa.types.is_dictionary(column.type) else column.type
    if pa.types.is_floating(kind) or pa.types.is_integer(kind) or pa.types.is_boolean(kind) or pa.types.is_decimal(kind):
        return None
    return [v for v in pc.unique(column.cast(pa.string())).to_pylist() if v is not None]


def _pandas_column(frame, name, values):
    pd = _import("pandas", "PandasStream")
    column = frame[name]
    if values is None:
        return pd.to_numeric(column).to_numpy(dtype=np.float64, na_value=np.nan), None
    text = column.astype("string")
    codes = pd.Index(list(values), dtype="string").get_indexer(text)  # -1: missing, or not a category
    strange = text[(codes < 0) & text.notna().to_numpy()]
    return np.where(codes < 0, np.nan, codes.astype(np.float64)), (strange.iloc[0] if len(strange) else None)


def _pandas_distinct(frame, name):
    pd = _import("pandas", "PandasStream")
    column = frame[name]
    if pd.api.types.is_numeric_dtype(column.dtype) or pd.api.types.is_bool_dtype(column.dtype):
        return None
    return [str(v) for v in column.dropna().astype("string").unique()]


def _polars_column(frame, name, values):
    pl = _import("polars", "PolarsStream")
    column = frame[name]
    if values is None:
        return column.cast(pl.Float64).to_numpy(), None
    text = column.cast(pl.String)
    index = text.cast(pl.Enum(list(values)), strict=False).to_physical().cast(pl.Float64)
    strange = text.filter(index.is_null() & text.is_not_null())
    return index.to_numpy(), (strange[0] if len(strange) else None)


def _polars_distinct(frame, name):
    column = frame[name]
    if column.dtype.is_numeric() or str(column.dtype) == "Boolean":
        return None
    pl = _import("polars", "PolarsStream")
    return [v for v in column.cast(pl.String).unique().to_list() if v is not None]


def _targets(schema: Schema) -> list[str]:
    return schema.label_names if schema.is_multilabel() else [schema.target_name]


def _encode_table(schema: Schema, table, column, unknown: str) -> tuple[np.ndarray, np.ndarray]:
    """The rows of a table as `(X, y)` for `schema`."""
    nominal, parts = schema.get_nominal_attributes(), []
    for name in schema.feature_names:
        values, strange = column(table, name, nominal.get(name))
        if strange is not None and unknown == "error":
            raise ValueError(f"column '{name}': {strange!r} is not one of the categories of the schema")
        parts.append(values)
    X = np.column_stack(parts) if parts else np.zeros((0, 0))
    if schema.is_multilabel():
        y = np.column_stack([column(table, name, None)[0] for name in schema.label_names])
        if not np.isin(y, (0, 1)).all():
            raise ValueError("the label columns must hold only 0 and 1")
        return X, y.astype(np.int64)
    if schema.is_regression():
        y = column(table, schema.target_name, None)[0]
        if not np.isfinite(y).all():
            raise ValueError(f"column '{schema.target_name}': regression targets must be finite")
        return X, y
    y, strange = column(table, schema.target_name, schema.get_label_values())
    if strange is not None or np.isnan(y).any():
        raise ValueError(f"column '{schema.target_name}': {'a missing value' if strange is None else repr(strange)} is not a class of the schema")
    return X, y.astype(np.uint32)


def _infer_schema(tables, names: Sequence[str], distinct, target: str, features, target_type: str, dataset_name: str) -> Schema:
    """A schema read from the data: numeric columns are numeric features, the others nominal with their distinct
    values in sorted order; the classes are the distinct values of the target, sorted."""
    if target_type not in ("categorical", "numeric"):
        raise ValueError("target_type must be 'categorical' or 'numeric'")
    if target not in names:
        raise ValueError(f"there is no column '{target}'")
    features = [name for name in names if name != target] if features is None else list(features)
    seen: dict = {name: set() for name in (*features, target)}
    numeric = dict.fromkeys(seen, True)
    for table in tables:
        for name in seen:
            values = distinct(table, name)
            if values is not None:
                numeric[name] = False
                seen[name].update(values)
            elif name == target and target_type == "categorical":
                seen[name].update(str(v) for v in np.unique(_numbers(table, name, distinct)))
    nominal = {name: sorted(seen[name]) for name in features if not numeric[name]}
    if target_type == "numeric":
        return Schema(features, None, nominal, target, dataset_name)
    return Schema(features, sorted(seen[target], key=_label_key), nominal, target, dataset_name)


def _label_key(label: str):
    try:
        return (0, float(label), label)
    except ValueError:
        return (1, 0.0, label)


def _numbers(table, name, distinct) -> list:
    """The distinct values of a numeric target column, written as a class label: 1, not 1.0."""
    column = {_arrow_distinct: _arrow_column, _pandas_distinct: _pandas_column, _polars_distinct: _polars_column}[distinct]
    values = column(table, name, None)[0]
    values = values[~np.isnan(values)]
    return [int(v) if float(v).is_integer() else float(v) for v in np.unique(values)]


def _checked(unknown: str) -> str:
    if unknown not in ("missing", "error"):
        raise ValueError("unknown is 'missing' or 'error'")
    return unknown


class ArrowStream(IterableStream):
    """A stream over Apache Arrow data: a `pyarrow.Table`, a `RecordBatch`,
    a list of record batches, or anything that yields record batches as it
    is iterated (a `RecordBatchReader`, a Flight or IPC reader, a dataset
    scanner). One batch is in memory at a time.

    Give `schema`, or `target` to read the schema from the data: numeric
    columns are numeric features and the others nominal, with their
    distinct values in sorted order as categories; the classes are the
    distinct values of the target (`target_type="numeric"` for
    regression); `features` chooses the columns (default: all but the
    target). Reading the schema takes a pass over the data, so a source
    that can be read only once (a reader) needs `schema`. With a
    `MultiLabelSchema` the label columns are read as the target.

    Nulls are missing values. A value of a nominal column that the schema
    does not declare is a missing value with `unknown="missing"` and raises
    with `unknown="error"`; a class the schema does not declare always
    raises. A table restarts; a reader cannot, as in `IterableStream`."""

    def __init__(self, source, schema: Schema | None = None, target: str | None = None, features: Sequence[str] | None = None,
                 target_type: str = "categorical", unknown: str = "missing", dataset_name: str = "arrow"):
        pa = _import("pyarrow", "ArrowStream")
        self._unknown = _checked(unknown)
        if isinstance(source, pa.RecordBatch):
            source = [source]
        elif isinstance(source, pa.Table):
            source = _TableBatches(source)
        if schema is None:
            if target is None:
                raise ValueError("give schema, or target to read the schema from the data")
            if iter(source) is source:
                raise ValueError("this source can be read only once, so its schema cannot be read from it first: give schema")
            first = next(iter(source), None)
            if first is None:
                raise ValueError("the source has no data to read a schema from")
            schema = _infer_schema(source, first.schema.names, _arrow_distinct, target, features, target_type, dataset_name)
        self._batches = source
        super().__init__(schema, source)
        self._once = iter(source) is source  # a reader: it cannot be opened again

    def _open(self):
        columns = [*self._schema.feature_names, *_targets(self._schema)]
        return (_encode_table(self._schema, batch.select(columns), _arrow_column, self._unknown) for batch in iter(self._batches))

    def __str__(self) -> str:
        return f"{type(self).__name__}({self._schema.dataset_name})"


class _TableBatches:
    """The record batches of a table, as many times as asked."""

    def __init__(self, table):
        self._table = table

    def __iter__(self):
        return iter(self._table.to_batches())


class _ParquetBatches:
    def __init__(self, path: str, batch_size: int, columns=None):
        self._path, self._batch_size, self.columns = path, batch_size, columns

    def __iter__(self):
        parquet = _import("pyarrow.parquet", "ParquetStream")
        return parquet.ParquetFile(self._path).iter_batches(batch_size=self._batch_size, columns=self.columns)


class ParquetStream(ArrowStream):
    """A Parquet file read `batch_size` rows at a time, so that a file
    larger than memory can be evaluated; only the columns of the schema are
    read. Parameters and encoding are those of `ArrowStream`. Without
    `schema`, the schema is read from the file with one pass over the
    columns it needs, before the stream starts. It restarts by opening the
    file again. Needs `pyarrow`."""

    def __init__(self, path: str | Path, schema: Schema | None = None, target: str | None = None, features: Sequence[str] | None = None,
                 target_type: str = "categorical", batch_size: int = 10_000, unknown: str = "missing"):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._path = str(path)
        wanted = None if schema is None and features is None else [*(schema.feature_names if schema else features), *(_targets(schema) if schema else [target])]
        batches = _ParquetBatches(self._path, int(batch_size), wanted)
        super().__init__(batches, schema, target, features, target_type, unknown, Path(self._path).stem)
        batches.columns = [*self._schema.feature_names, *_targets(self._schema)]

    def __str__(self) -> str:
        return f"ParquetStream({self._path})"


class _FrameStream(_ArrayStream):
    """A data frame in memory, encoded once into arrays."""

    _column = _distinct = _name = None

    def __init__(self, frame, schema: Schema | None = None, target: str | None = None, features: Sequence[str] | None = None,
                 target_type: str = "categorical", unknown: str = "missing", dataset_name: str | None = None):
        column, distinct = type(self)._column, type(self)._distinct
        if schema is None:
            if target is None:
                raise ValueError("give schema, or target to read the schema from the data")
            schema = _infer_schema([frame], [str(c) for c in frame.columns], distinct, target, features, target_type, dataset_name or self._name)
        missing = [name for name in (*schema.feature_names, *_targets(schema)) if name not in frame.columns]
        if missing:
            raise ValueError(f"columns not in the data: {missing}")
        X, y = _encode_table(schema, frame, column, _checked(unknown))
        super().__init__(np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(y), schema)

    def next_instance(self):
        """The next row: a `MultiLabelInstance` if the schema is multi-label, otherwise a `LabeledInstance`
        or a `RegressionInstance`. Raises StopIteration at the end."""
        if not self._schema.is_multilabel():
            return super().next_instance()
        i = self._pos
        if i >= len(self._y):
            raise StopIteration("the stream has no more instances")
        self._pos = i + 1
        return MultiLabelInstance(self._schema, self._X[i], self._y[i])


class PandasStream(_FrameStream):
    """A stream over a pandas `DataFrame`, encoded once into arrays (the
    frame is not kept, and later changes to it are not seen).

    Give `schema`, or `target` to read the schema from the frame: numeric
    and boolean columns are numeric features and the others (strings,
    categories) nominal, with their distinct values in sorted order; the
    classes are the distinct values of the target (`target_type="numeric"`
    for regression); `features` chooses the columns (default: all but the
    target). With a `MultiLabelSchema` the label columns are the target.

    Missing values (`NaN`, `None`, `pd.NA`) stay missing. With a schema of
    your own, a value of a nominal column that it does not declare is a
    missing value with `unknown="missing"` and raises with
    `unknown="error"`; a class it does not declare always raises."""

    _column, _distinct, _name = staticmethod(_pandas_column), staticmethod(_pandas_distinct), "pandas"


class PolarsStream(_FrameStream):
    """A stream over a Polars `DataFrame`, encoded once into arrays.
    Parameters, schema and encoding are those of `PandasStream`; nulls are
    missing values. A `LazyFrame` has to be collected first."""

    _column, _distinct, _name = staticmethod(_polars_column), staticmethod(_polars_distinct), "polars"


class AsyncIterableStream:
    """A stream over an asynchronous source: an async generator, a
    websocket, a message consumer of an asyncio client.

        async for instance in AsyncIterableStream(schema, source):
            prediction = learner.predict(instance)
            learner.train(instance)

    `source` yields what `IterableStream` takes: instances, `(x, y)` pairs
    or `(X, y)` chunks, checked against the schema in the same way. It is
    read once, as it arrives, and at most one chunk is in memory.
    `position` counts the instances given. The evaluation functions are
    synchronous and do not take it: use the loop above, or collect a block
    and evaluate that."""

    def __init__(self, schema: Schema, source):
        self._schema, self._source, self._position = schema, source.__aiter__(), 0
        self._sync = IterableStream(schema, self._arrived())
        self._item = None

    def _arrived(self):
        while True:  # hands the synchronous checks whatever has just arrived
            yield self._item

    def get_schema(self) -> Schema:
        """The schema given at construction."""
        return self._schema

    @property
    def position(self) -> int:
        return self._position

    def __aiter__(self):
        return self

    async def __anext__(self):
        while not self._sync._buffer:
            self._item = await self._source.__anext__()  # StopAsyncIteration ends the stream
            self._sync._fill()
        self._position += 1
        return self._sync._buffer.popleft()

    def __str__(self) -> str:
        return f"AsyncIterableStream({self._schema.dataset_name})"


__all__ = ["Schema", "MultiLabelSchema", "Stream", "NumpyStream", "MultiLabelNumpyStream", "ARFFStream", "CSVStream", "IterableStream",
           "CSVChunkStream", "ArrowStream", "ParquetStream", "PandasStream", "PolarsStream", "AsyncIterableStream", "stream_from_file"]
