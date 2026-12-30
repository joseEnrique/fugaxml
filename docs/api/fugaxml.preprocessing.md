# `fugaxml.preprocessing`

Incremental transforms and their composition with a learner.

## `Chain`

```python
Chain(schema: Schema, *steps)
```

Transforms one after another, as one transform: each of `steps` is a
transform class or a function that takes the schema it will receive.

| Method | What it does |
|---|---|
| `learn_target(inputs, y) -> None` | Gives the target to the transforms that learn from it, each with the values it received (`inputs`). |
| `transform(x) -> np.ndarray` | `x` through every transform in order, without changing their state. |
| `update(x) -> np.ndarray` | Update every transform with `x`, each one with the output of the one before, and return the last output. `inputs` keeps what the transforms that learn from the target received. |

## `EntityFeatures`

```python
EntityFeatures(schema: Schema, values: Sequence[str], entity: str | None = None, time: str | None = None, lags: Sequence[int] = (), differences: Sequence[int] = (), windows: Sequence[int] = (), ewma: Sequence[float] = (), elapsed: bool = False, max_entities: int = 10000, max_idle: float | None = None, late: str = 'missing')
```

Features from the earlier readings of the same entity (a machine, a
user), added after the original columns:

- `lags=[1, 2]`: the value 1 and 2 readings before (`v_lag1`, `v_lag2`);
- `differences=[1]`: this value minus the one before (`v_diff1`);
- `windows=[5]`: the mean of the last 5 readings, this one included (`v_mean5`);
- `ewma=[0.3]`: the exponentially weighted mean, this one included (`v_ewma0.3`);
- `elapsed=True`: the time since the previous reading (`<time>_elapsed`).

`values` are the columns they are computed from; `entity` the column
that says whose reading it is (None: all readings are of one entity);
`time` the column with the time of the reading. What is not known yet
is NaN.

Memory is bounded: at most `max_entities` are remembered, each with the
readings its features need; beyond that the entity seen longest ago is
forgotten. With `max_idle`, an entity without readings for longer than
that starts again from nothing. A reading older than the last one of
its entity cannot be placed in a history that has moved on: with
`late="missing"` its features are NaN and the state is left alone, with
`late="error"` it raises. `entities`, `late_readings`, `evicted` and
`expired` count what happened.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `FeatureHasher`

```python
FeatureHasher(schema: Schema, n_features: int = 1024, alternate_sign: bool = True)
```

The hashing trick: an instance becomes `n_features` columns
(`hash_0`, `hash_1`, ...) whatever the number of columns or categories
it has. A numeric column adds its value at the place given by the hash
of its name; a nominal column adds 1 at the place of `name=category`.
With `alternate_sign` the hash also decides whether it adds or
subtracts, so that collisions tend to cancel. Missing values and
categories the schema does not declare add nothing.

The hash and the places are those of scikit-learn's `FeatureHasher`
(MurmurHash3, 32 bits) on the record `{name: value or category}`.

`transform_record(record)` hashes a record that needs no schema: a dict
from names to numbers or strings (`{"user": "u81", "amount": 3.5}`).
A category never seen before gets a place like any other, which is what
the trick is for; build an instance with it for a learner whose schema
is this transform's.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `transform_record(record) -> np.ndarray` | Hash a dict from names to values into a vector of `n_features` values. A string value is hashed as the token `name=value` with value 1; a number as the token `name` with its value; None and NaN are left out. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `Imputer`

```python
Imputer(schema: Schema)
```

Replaces missing values (NaN): in a numeric column by the mean of the
values seen so far (0 before the first), in a nominal column by its most
frequent category so far. In a nominal column a value that is not one
of the categories of the schema is a missing value too.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `MinMaxScaler`

```python
MinMaxScaler(schema: Schema, window_size: int | None = None)
```

Puts numeric columns between 0 and 1 with the smallest and largest
value seen so far, the current one included; with `window_size`, those
of the last `window_size` values, so that one extreme value is forgotten.
A column with a single distinct value gives 0; nominal columns and
missing values pass unchanged.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `OneHotEncoder`

```python
OneHotEncoder(schema: Schema)
```

One 0/1 column per category of every nominal column, named
`column=value`. A value that is not one of the categories of the schema
(unknown, or missing) gives zeros in all of them.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `Pipeline`

```python
Pipeline(schema: Schema, *steps)
```

Transforms in front of a learner; a learner itself.

    model = Pipeline(schema, Imputer, StandardScaler, HoeffdingTree)

Every step is a class or a function that takes the schema it will
receive and returns the transform; the last one returns the learner,
built with the schema the transforms produce (`output_schema`).

Each event updates the transforms once, when it is first seen (at
`predict`, or at `train` for an instance that was never predicted),
and the learner predicts from the representation computed then. When
the label arrives the learner trains on that same representation, not
on one recomputed with a state that has moved on: `predict_with_context`
returns it as the context, and `DelayedLabels` and
`prequential_evaluation` hand it back (see `fugaxml._context`). In a
loop of your own, `predict(instance)` followed by `train(instance)` on
the same object does the same; with labels that come later, keep the
context and pass it to `train`.

| Method | What it does |
|---|---|
| `predict(instance)` | The learner's prediction for the instance as the transforms represent it. The transforms are updated with the instance the first time it is seen. |
| `predict_proba(instance)` | The learner's `predict_proba` for the instance as the transforms represent it. The transforms are updated with the instance the first time it is seen. |
| `predict_with_context(instance)` | The prediction, and as the context the representation it was made from. |
| `train(instance, prediction=None, context=None) -> None` | Train the learner on the representation of the instance: that of `context` (from `predict_with_context`) if given, otherwise the one computed when the instance was first seen. The transforms that learn from the target receive it here. `prediction` is passed on to a learner that takes it. |
| `transform(instance) -> Instance` | The instance as the learner would see it now; changes nothing. |

## `RobustScaler`

```python
RobustScaler(schema: Schema, window_size: int = 1000, quantile_range: tuple[float, float] = (0.25, 0.75))
```

Centres numeric columns on the median of their last `window_size`
values, the current one included, and divides by the distance between
two quantiles of them (`quantile_range`, the quartiles by default), so
that a few extreme values do not set the scale. A column whose two
quantiles are equal is only centred; nominal columns and missing values
pass unchanged. Memory: `window_size` values per numeric column.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `RollingQuantiles`

```python
RollingQuantiles(schema: Schema, values: Sequence[str], window_size: int, quantiles: Sequence[float] = (0.25, 0.5, 0.75))
```

Adds, after the original columns, quantiles of the last
`window_size` values of each of the columns `values`, the current one
included (`v_q0.5_50`), exact, with linear interpolation between the two
nearest values (NumPy's default). Missing values are not counted; NaN
before the first value. Memory: `window_size` values per column.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `RollingVariance`

```python
RollingVariance(schema: Schema, values: Sequence[str], window_size: int)
```

Adds, after the original columns, the variance (of the population)
of the last `window_size` values of each of the columns `values`, the
current one included (`v_var_50`). Missing values are not counted; NaN
before the first value. For features per machine or user, see
`EntityFeatures`.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `Select`

```python
Select(schema: Schema, columns: Sequence[str])
```

Keeps the named columns, in the order given.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The kept columns of `x`, in the order given at construction. `Select` has no state, so `update` and `transform` are the same function. |
| `update(x) -> np.ndarray` | The kept columns of `x`, in the order given at construction. `Select` has no state, so `update` and `transform` are the same function. |

## `SelectKBest`

```python
SelectKBest(schema: Schema, k: int)
```

Incremental feature selection with the target: the `k` numeric
columns that score highest so far pass, and the others are returned as
missing values (NaN). The score is the ANOVA F statistic for a classification schema and
the squared Pearson correlation for a regression one, both kept up to
date with every label, so the selection follows the stream.

The width of the instance does not change: a learner would not survive
its columns changing meaning, so a column that is not selected is
missing rather than removed (and not 0, which a learner that keeps
statistics per column would take for data). The learner behind has to
accept missing values. Nominal columns pass unchanged and do not count
towards `k`. Every column passes until the first label.

As a step of a `Pipeline` it receives the target when the pipeline
trains (with the values it had seen for that instance). Used alone,
call `learn_target(x, y)` with a class index or a number.

| Method | What it does |
|---|---|
| `learn_target(x, y) -> None` | Give the selector the target `y` (a class index or a number) of the instance whose values, as the selector received them, are `x`. |
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `StandardScaler`

```python
StandardScaler(schema: Schema)
```

Standardises numeric columns with the mean and the standard deviation
of the values seen so far, the current one included. A column without
spread yet gives 0; nominal columns and missing values pass unchanged.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |

## `Union`

```python
Union(schema: Schema, *steps)
```

The outputs of several transforms of the same input, side by side.
Each of `steps` is a transform class or a function that takes the input
schema and returns a transform. Their column names must not repeat.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The outputs of every transform for `x`, joined in one vector, without changing their state. |
| `update(x) -> np.ndarray` | Update every transform with `x` and return their outputs joined in one vector. |

## `VarianceThreshold`

```python
VarianceThreshold(schema: Schema, threshold: float = 0.0)
```

Incremental feature selection without a target: a numeric column
passes while the variance of its values so far is above `threshold`;
otherwise it is returned as a missing value (NaN). The width of the
instance does not change, so the columns a learner sees keep their
meaning. Nominal columns pass unchanged.

| Method | What it does |
|---|---|
| `transform(x) -> np.ndarray` | The feature vector `x` transformed with what has been learned so far; the state does not change. |
| `update(x) -> np.ndarray` | Learn from the feature vector `x` and return it transformed, as a new array. |
