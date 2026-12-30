# `fugaxml.stream`

Schemas and streams, mirroring `capymoa.stream`.

## `ARFFStream`

```python
ARFFStream(path: str | Path, CLI: str | None = None, class_index: int = -1, dataset_name: str | None = None)
```

A stream read from a dense ARFF file whose last attribute is the class.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances. |
| `has_more_instances() -> bool` | True while there are rows left to read. |
| `next_instance() -> LabeledInstance` | The next row as a `LabeledInstance`, or a `RegressionInstance` if the schema is of regression. Raises StopIteration at the end. |
| `restart() -> None` | Go back to the first row. |
| `seek(position: int) -> None` | Make row `position` the next one to read (the number of rows is allowed: the end). ValueError outside that range. |

## `ArrowStream`

```python
ArrowStream(source, schema: Schema | None = None, target: str | None = None, features: Sequence[str] | None = None, target_type: str = 'categorical', unknown: str = 'missing', dataset_name: str = 'arrow')
```

A stream over Apache Arrow data: a `pyarrow.Table`, a `RecordBatch`,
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
raises. A table restarts; a reader cannot, as in `IterableStream`.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema given at construction. |
| `has_more_instances() -> bool` | True if there is another instance; finding out may read the next piece of the source. |
| `next_instance()` | The next instance. Raises StopIteration when the source is exhausted. |
| `restart() -> None` | Read the source again from the start. Nothing to do if nothing was read yet; ValueError if the source can be read only once and reading has begun. |
| `seek(position: int) -> None` | Moves to where `position` instances have been read, by reading and discarding (a source has no index). Going back restarts the source, which one that can be read only once refuses. |

## `AsyncIterableStream`

```python
AsyncIterableStream(schema: Schema, source)
```

A stream over an asynchronous source: an async generator, a
websocket, a message consumer of an asyncio client.

    async for instance in AsyncIterableStream(schema, source):
        prediction = learner.predict(instance)
        learner.train(instance)

`source` yields what `IterableStream` takes: instances, `(x, y)` pairs
or `(X, y)` chunks, checked against the schema in the same way. It is
read once, as it arrives, and at most one chunk is in memory.
`position` counts the instances given. The evaluation functions are
synchronous and do not take it: use the loop above, or collect a block
and evaluate that.

| Method | What it does |
|---|---|
| `get_schema() -> Schema` | The schema given at construction. |

## `CSVChunkStream`

```python
CSVChunkStream(path: str | Path, schema: Schema, chunk_size: int = 10000, delimiter: str = ',', unknown: str = 'missing')
```

A CSV file with a header row, read `chunk_size` rows at a time, so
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

It restarts by opening the file again. Multi-label schemas are not read.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema given at construction. |
| `has_more_instances() -> bool` | True if there is another instance; finding out may read the next piece of the source. |
| `next_instance()` | The next instance. Raises StopIteration when the source is exhausted. |
| `restart() -> None` | Read the source again from the start. Nothing to do if nothing was read yet; ValueError if the source can be read only once and reading has begun. |
| `seek(position: int) -> None` | Moves to where `position` instances have been read, by reading and discarding (a source has no index). Going back restarts the source, which one that can be read only once refuses. |

## `CSVStream`

```python
CSVStream(path: str | Path, dataset_name: str | None = None, class_index: int = -1, nominal: Sequence[str | int] | None = None, delimiter: str = ',')
```

A stream read from a CSV file with a header row.

Columns whose values are all numbers are numeric, the rest are nominal;
`nominal` forces columns (names or positions) to be nominal.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances. |
| `has_more_instances() -> bool` | True while there are rows left to read. |
| `next_instance() -> LabeledInstance` | The next row as a `LabeledInstance`, or a `RegressionInstance` if the schema is of regression. Raises StopIteration at the end. |
| `restart() -> None` | Go back to the first row. |
| `seek(position: int) -> None` | Make row `position` the next one to read (the number of rows is allowed: the end). ValueError outside that range. |

## `IterableStream`

```python
IterableStream(schema: Schema, source)
```

A stream over any iterable, read once and never held in memory: a
generator, a database cursor, a queue consumer, the batches of a
Parquet file.

`source` yields instances, or `(x, y)` pairs, or `(X, y)` chunks with one
row per instance. `y` follows the schema, which is given and does not
depend on what has been read: a class index or a class label, a number
for regression, a 0/1 vector for a multi-label schema.

`restart()` starts again only if the source can be iterated again (a
list, an object with `__iter__`); a generator or an iterator cannot, and
restarting it after reading raises. `prequential_evaluation` restarts
the stream by default, which is harmless before anything is read.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema given at construction. |
| `has_more_instances() -> bool` | True if there is another instance; finding out may read the next piece of the source. |
| `next_instance()` | The next instance. Raises StopIteration when the source is exhausted. |
| `restart() -> None` | Read the source again from the start. Nothing to do if nothing was read yet; ValueError if the source can be read only once and reading has begun. |
| `seek(position: int) -> None` | Moves to where `position` instances have been read, by reading and discarding (a source has no index). Going back restarts the source, which one that can be read only once refuses. |

## `MultiLabelNumpyStream`

```python
MultiLabelNumpyStream(X: np.ndarray, Y: np.ndarray, dataset_name: str = 'No_Name', feature_names: Sequence[str] | None = None, label_names: Sequence[str] | None = None)
```

A stream of multi-label instances over arrays: `X` is
`(instances, features)` and `Y` is `(instances, labels)` of 0 and 1.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances. |
| `has_more_instances() -> bool` | True while there are rows left to read. |
| `next_instance() -> MultiLabelInstance` | The next row as a `MultiLabelInstance`. Raises StopIteration at the end. |
| `restart() -> None` | Go back to the first row. |
| `seek(position: int) -> None` | Make row `position` the next one to read (the number of rows is allowed: the end). ValueError outside that range. |

## `MultiLabelSchema`

```python
MultiLabelSchema(feature_names: Sequence[str], label_names: Sequence[str], nominal_attributes: dict[str, Sequence[str]] | None = None, dataset_name: str = 'unnamed')
```

A schema whose target is a set of labels: each instance has a 0/1
vector with one position per name in `label_names`, in that order.

It is neither a classification schema (one class per instance) nor a
regression one: `is_classification()` and `is_regression()` are both
False, `is_multilabel()` is True, and `get_num_classes()` raises, so a
learner written for one class per instance refuses it instead of
reading it wrongly. `get_num_labels()` is the length of the vector.

| Method | What it does |
|---|---|
| `check_labels(y_labels, allow_unknown: bool = False) -> np.ndarray` | `y_labels` as an int64 vector, after checking its length and that it holds only 0 and 1 (and -1, a label whose value is not known, with `allow_unknown`). |
| `from_custom(features: Sequence[str], target: str, categories: dict[str, Sequence[str]] \| None = None, name: str = 'unnamed') -> "'Schema'"` | Same signature as `capymoa.stream.Schema.from_custom`: `features` lists every attribute including the target; `categories` maps each nominal attribute (and the target) to its values. |
| `get_index_for_label(y: str) -> int` | The class index of label `y` (compared as a string); KeyError if the schema has no such label. |
| `get_label_indexes() -> Sequence[int]` | The class indexes: 0 to the number of classes minus one. |
| `get_label_values() -> Sequence[str]` | The class labels, in the order of their indexes (empty for regression). |
| `get_nominal_attributes() -> dict[str, Sequence[str]]` | The nominal features, in column order: name -> list of its values. |
| `get_num_attributes() -> int` | Number of features (the target is not counted). |
| `get_num_classes() -> int` | Raises ValueError: a multi-label schema has labels, not classes (use `get_num_labels()`). |
| `get_num_labels() -> int` | Number of labels of each instance. |
| `get_num_nominal_attributes() -> int` | Number of nominal (categorical) features. |
| `get_num_numeric_attributes() -> int` | Number of numeric features. |
| `get_numeric_attributes() -> Sequence[str]` | Names of the numeric features, in column order. |
| `get_value_for_index(y_index: int \| None) -> str \| None` | The label of class index `y_index`; None for None. |
| `is_classification() -> bool` | False: the target is a vector of labels, not one class. |
| `is_compatible_with(other: "'Schema'") -> bool` | True if `other` is a multi-label schema with the same features and the same label names. |
| `is_multilabel() -> bool` | True. |
| `is_regression() -> bool` | True if the target is a number. |
| `is_y_index_in_range(y_index: int) -> bool` | True if `y_index` is the index of one of the classes. |

## `NumpyStream`

```python
NumpyStream(X: np.ndarray, y: np.ndarray, dataset_name: str = 'No_Name', feature_names: Sequence[str] | None = None, target_name: str | None = None, target_type: str = 'categorical')
```

A stream over NumPy arrays (same constructor as CapyMOA's).

`y` may hold class indices or arbitrary labels; the distinct values, in
sorted order, become the class labels (as strings).

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances. |
| `has_more_instances() -> bool` | True while there are rows left to read. |
| `next_instance() -> LabeledInstance` | The next row as a `LabeledInstance`, or a `RegressionInstance` if the schema is of regression. Raises StopIteration at the end. |
| `restart() -> None` | Go back to the first row. |
| `seek(position: int) -> None` | Make row `position` the next one to read (the number of rows is allowed: the end). ValueError outside that range. |

## `PandasStream`

```python
PandasStream(frame, schema: Schema | None = None, target: str | None = None, features: Sequence[str] | None = None, target_type: str = 'categorical', unknown: str = 'missing', dataset_name: str | None = None)
```

A stream over a pandas `DataFrame`, encoded once into arrays (the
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
`unknown="error"`; a class it does not declare always raises.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances. |
| `has_more_instances() -> bool` | True while there are rows left to read. |
| `next_instance()` | The next row: a `MultiLabelInstance` if the schema is multi-label, otherwise a `LabeledInstance` or a `RegressionInstance`. Raises StopIteration at the end. |
| `restart() -> None` | Go back to the first row. |
| `seek(position: int) -> None` | Make row `position` the next one to read (the number of rows is allowed: the end). ValueError outside that range. |

## `ParquetStream`

```python
ParquetStream(path: str | Path, schema: Schema | None = None, target: str | None = None, features: Sequence[str] | None = None, target_type: str = 'categorical', batch_size: int = 10000, unknown: str = 'missing')
```

A Parquet file read `batch_size` rows at a time, so that a file
larger than memory can be evaluated; only the columns of the schema are
read. Parameters and encoding are those of `ArrowStream`. Without
`schema`, the schema is read from the file with one pass over the
columns it needs, before the stream starts. It restarts by opening the
file again. Needs `pyarrow`.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema given at construction. |
| `has_more_instances() -> bool` | True if there is another instance; finding out may read the next piece of the source. |
| `next_instance()` | The next instance. Raises StopIteration when the source is exhausted. |
| `restart() -> None` | Read the source again from the start. Nothing to do if nothing was read yet; ValueError if the source can be read only once and reading has begun. |
| `seek(position: int) -> None` | Moves to where `position` instances have been read, by reading and discarding (a source has no index). Going back restarts the source, which one that can be read only once refuses. |

## `PolarsStream`

```python
PolarsStream(frame, schema: Schema | None = None, target: str | None = None, features: Sequence[str] | None = None, target_type: str = 'categorical', unknown: str = 'missing', dataset_name: str | None = None)
```

A stream over a Polars `DataFrame`, encoded once into arrays.
Parameters, schema and encoding are those of `PandasStream`; nulls are
missing values. A `LazyFrame` has to be collected first.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances. |
| `has_more_instances() -> bool` | True while there are rows left to read. |
| `next_instance()` | The next row: a `MultiLabelInstance` if the schema is multi-label, otherwise a `LabeledInstance` or a `RegressionInstance`. Raises StopIteration at the end. |
| `restart() -> None` | Go back to the first row. |
| `seek(position: int) -> None` | Make row `position` the next one to read (the number of rows is allowed: the end). ValueError outside that range. |

## `Schema`

```python
Schema(feature_names: Sequence[str], label_values: Sequence[str] | None, nominal_attributes: dict[str, Sequence[str]] | None = None, target_name: str = 'class', dataset_name: str = 'unnamed')
```

Describes the features and the target of a stream. `label_values=None`
makes it a regression schema (numeric target).

| Method | What it does |
|---|---|
| `from_custom(features: Sequence[str], target: str, categories: dict[str, Sequence[str]] \| None = None, name: str = 'unnamed') -> "'Schema'"` | Same signature as `capymoa.stream.Schema.from_custom`: `features` lists every attribute including the target; `categories` maps each nominal attribute (and the target) to its values. |
| `get_index_for_label(y: str) -> int` | The class index of label `y` (compared as a string); KeyError if the schema has no such label. |
| `get_label_indexes() -> Sequence[int]` | The class indexes: 0 to the number of classes minus one. |
| `get_label_values() -> Sequence[str]` | The class labels, in the order of their indexes (empty for regression). |
| `get_nominal_attributes() -> dict[str, Sequence[str]]` | The nominal features, in column order: name -> list of its values. |
| `get_num_attributes() -> int` | Number of features (the target is not counted). |
| `get_num_classes() -> int` | Number of classes (0 for regression). |
| `get_num_nominal_attributes() -> int` | Number of nominal (categorical) features. |
| `get_num_numeric_attributes() -> int` | Number of numeric features. |
| `get_numeric_attributes() -> Sequence[str]` | Names of the numeric features, in column order. |
| `get_value_for_index(y_index: int \| None) -> str \| None` | The label of class index `y_index`; None for None. |
| `is_classification() -> bool` | True if the target is a class. |
| `is_compatible_with(other: "'Schema'") -> bool` | True if `other` has the same features, nominal values, labels and kind of target. |
| `is_multilabel() -> bool` | False: an instance of this schema has one target (`MultiLabelSchema` answers True). |
| `is_regression() -> bool` | True if the target is a number. |
| `is_y_index_in_range(y_index: int) -> bool` | True if `y_index` is the index of one of the classes. |

## `Stream`

```python
Stream()
```

Base class of streams (same protocol as `capymoa.stream.Stream`).

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances. Subclasses implement it. |
| `has_more_instances() -> bool` | True while `next_instance()` has an instance to give. Subclasses implement it. |
| `next_instance() -> LabeledInstance` | The next instance of the stream. Subclasses implement it. |
| `restart() -> None` | Go back to the first instance. Subclasses implement it. |

## `stream_from_file`

```python
stream_from_file(path_to_csv_or_arff: str | Path, dataset_name: str = 'NoName', class_index: int = -1, target_type: str | None = None) -> Stream
```

Create a stream from a `.csv` or `.arff` file (as in CapyMOA).
