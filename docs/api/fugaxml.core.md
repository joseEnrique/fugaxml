# `fugaxml.core`

Instances, as in `capymoa.core`.

## `Instance`

```python
Instance(schema: "'Schema'", x: np.ndarray)
```

An unlabeled instance: a feature vector plus its schema.

| Method | What it does |
|---|---|
| `from_array(schema: "'Schema'", x) -> "'Instance'"` | An instance of `schema` from a feature vector `x` (converted to float64). ValueError if `x` is not one value per feature. |

## `LabeledInstance`

```python
LabeledInstance(schema: "'Schema'", x: np.ndarray, y_index: int)
```

An instance with its class label (index and name).

| Method | What it does |
|---|---|
| `from_array(schema: "'Schema'", x, y_index: int) -> "'LabeledInstance'"` | A labelled instance from a feature vector `x` and its class index. ValueError if `x` is not one value per feature or `y_index` is not a class of the schema. |

## `MultiLabelInstance`

```python
MultiLabelInstance(schema: "'Schema'", x: np.ndarray, y_labels: np.ndarray)
```

An instance with several labels at once: `y_labels` is a 0/1 vector
with one position per label of the schema (`stream.MultiLabelSchema`).

| Method | What it does |
|---|---|
| `from_array(schema: "'Schema'", x, y_labels) -> "'MultiLabelInstance'"` | A multi-label instance from a feature vector `x` and its labels `y_labels`, which the schema checks (`schema.check_labels`). ValueError if `x` is not one value per feature. |

## `RegressionInstance`

```python
RegressionInstance(schema: "'Schema'", x: np.ndarray, y_value: float)
```

An instance with a numeric target.

| Method | What it does |
|---|---|
| `from_array(schema: "'Schema'", x, y_value: float) -> "'RegressionInstance'"` | A regression instance from a feature vector `x` and its target `y_value` (converted to float). ValueError if `x` is not one value per feature. |
