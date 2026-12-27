# Scaling, rolling statistics, hashing and feature selection

Transforms that keep what they need as the stream passes, to put in front
of a learner in a `Pipeline`. Their state and arithmetic are in the Rust
core, and all of them are saved with `pickle`.

## 1. Scaling that survives extreme values

`StandardScaler` uses the mean and deviation of everything seen, so one
absurd reading moves the scale. `RobustScaler` uses the median and the
quartiles of the last `window_size` values; `MinMaxScaler` puts values
between 0 and 1, over everything seen or over a window.

```python
import numpy as np

from fugaxml.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from fugaxml.stream import Schema

rng = np.random.default_rng(0)
schema = Schema(["temperature", "pressure"], ["no", "yes"])
readings = rng.normal([70.0, 5.0], [5.0, 0.3], size=(2000, 2))
scalers = {"standard": StandardScaler(schema), "robust": RobustScaler(schema, window_size=500),
           "min-max": MinMaxScaler(schema), "min-max, window": MinMaxScaler(schema, window_size=500)}
for x in readings:
    for scaler in scalers.values():
        scaler.update(x)
for scaler in scalers.values():
    scaler.update(np.array([70000.0, 5.0]))          # a sensor fault
    for x in readings[:500]:
        scaler.update(x)
for name, scaler in scalers.items():
    print("%-16s a temperature of 75 becomes %.4f" % (name, scaler.transform(np.array([75.0, 5.0]))[0]))
```

<!-- output -->
```text
standard         a temperature of 75 becomes -0.0163
robust           a temperature of 75 becomes 0.8210
min-max          a temperature of 75 becomes 0.0004
min-max, window  a temperature of 75 becomes 0.7362
```

Nominal columns and missing values pass through the scalers unchanged.

## 2. Rolling variance and quantiles

They add columns after the original ones: the variance, or quantiles, of
the last `window_size` values of the columns you name.

```python
from fugaxml.preprocessing import Chain, RollingQuantiles, RollingVariance

features = Chain(schema, lambda s: RollingVariance(s, ["temperature"], 50),
                 lambda s: RollingQuantiles(s, ["pressure"], 50, quantiles=(0.1, 0.9)))
print(features.schema.feature_names)
for x in readings[:200]:
    out = features.update(x)
print(out.round(3).tolist())
print("variance of the last 50 temperatures: %.3f" % readings[150:200, 0].var())
```

<!-- output -->
```text
['temperature', 'pressure', 'temperature_var_50', 'pressure_q0.1_50', 'pressure_q0.9_50']
[71.813, 5.133, 18.391, 4.659, 5.249]
variance of the last 50 temperatures: 18.391
```

For the same statistics per machine or per user, see `EntityFeatures`
in [Pipelines](pipelines.md).

## 3. Feature hashing

`FeatureHasher` turns an instance into a fixed number of columns whatever
the number of categories: each category adds 1 at the place given by the
hash of `column=category`. It is the hash of scikit-learn's
`FeatureHasher`, so the columns are the same as there.

```python
from fugaxml.classifier import NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.preprocessing import FeatureHasher, OneHotEncoder, Pipeline
from fugaxml.stream import IterableStream

users = [f"u{i}" for i in range(300)]
pages = [f"p{i}" for i in range(300)]
clicks = Schema(["user", "page"], ["no", "yes"], {"user": users, "page": pages})
K = rng.integers(300, size=(20000, 2)).astype(float)
taste = rng.normal(size=(2, 300))
y = (taste[0][K[:, 0].astype(int)] + taste[1][K[:, 1].astype(int)] > 0).astype(int)
for name, steps in (("one column per category", [OneHotEncoder]), ("hashed to 64 columns", [lambda s: FeatureHasher(s, 64)]),
                    ("hashed to 256 columns", [lambda s: FeatureHasher(s, 256)])):
    model = Pipeline(clicks, *steps, NaiveBayes)
    results = prequential_evaluation(IterableStream(clicks, [(K, y)]), model)
    print("%-24s columns: %3d  accuracy: %.1f" % (name, model.output_schema.get_num_attributes(), results.cumulative.accuracy()))
```

<!-- output -->
```text
one column per category  columns: 600  accuracy: 89.4
hashed to 64 columns     columns:  64  accuracy: 60.0
hashed to 256 columns    columns: 256  accuracy: 68.3
```

Hashing trades accuracy for a fixed width: with 600 categories in 64
columns most columns hold several categories, and the model cannot tell
them apart. Use it when the categories are too many to list, or not known
in advance; when they fit, one column per category is better.

A record with names or categories that no schema lists is hashed with
`transform_record`: a category never seen before gets a place like any
other.

```python
hasher = FeatureHasher(clicks, 64)
row = hasher.transform_record({"user": "someone-new", "page": "p7", "seconds": 12.5})
print("columns:", len(row), "- places used:", np.flatnonzero(row).tolist(), "- values:", row[np.flatnonzero(row)].tolist())
```

<!-- output -->
```text
columns: 64 - places used: [10, 31, 51] - values: [1.0, 12.5, -1.0]
```

## 4. Incremental feature selection

`SelectKBest` keeps the `k` columns that best separate the classes so far
(or, for regression, that correlate most with the target) and returns the
others as missing values. The width does not change, so the columns a
learner sees keep their meaning while the selection moves. In a `Pipeline` it learns
from each label as the pipeline trains.

```python
from fugaxml.classifier import KNN
from fugaxml.preprocessing import SelectKBest
from fugaxml.stream import NumpyStream

y = rng.integers(2, size=6000)
X = rng.normal(size=(6000, 30))
X[:, 4] += 1.5 * y                                  # two columns carry the class; 28 are noise
X[:, 17] -= 1.5 * y
stream = NumpyStream(X, y)


def knn(s):
    return KNN(s, k=5, window_size=500)


plain = prequential_evaluation(stream, knn(stream.get_schema()))
stream.restart()
model = Pipeline(stream.get_schema(), StandardScaler, lambda s: SelectKBest(s, 2), knn)
selected = prequential_evaluation(stream, model)
print("nearest neighbours on 30 columns: %.1f" % plain.cumulative.accuracy())
print("after SelectKBest(2):             %.1f  selected: %s" % (selected.cumulative.accuracy(), model.transforms[1].selected))
```

<!-- output -->
```text
nearest neighbours on 30 columns: 73.2
after SelectKBest(2):             82.9  selected: ['attrib_4', 'attrib_17']
```

`VarianceThreshold(schema, threshold)` needs no target: a column passes
while its variance so far is above the threshold.

## 5. Categories the schema does not know

Every transform treats a category that the schema does not declare as a
missing value: `Imputer` replaces it with the most frequent category,
`OneHotEncoder` and `FeatureHasher` give it no column.

```python
from fugaxml.preprocessing import Imputer

kinds = Schema(["size", "kind"], ["no", "yes"], {"kind": ["x", "y", "z"]})
imputer = Imputer(kinds)
for kind in (1.0, 1.0, 2.0):                        # y, y, z
    imputer.update(np.array([3.0, kind]))
print("undeclared category 7 ->", imputer.transform(np.array([3.0, 7.0])).tolist())
print("one-hot of it        ->", OneHotEncoder(kinds).transform(np.array([3.0, 7.0])).tolist())
```

<!-- output -->
```text
undeclared category 7 -> [3.0, 1.0]
one-hot of it        -> [3.0, 0.0, 0.0, 0.0]
```

The sources apply the same rule when they read:
[Streams from pandas, Polars, Arrow and Parquet](data-sources.md).

## Limits

- `RobustScaler`, `RollingQuantiles` and the windowed `MinMaxScaler` keep
  `window_size` values per column, sorted; an update costs more as the
  window grows ([measurements](../reports/2026-12-27-data-integration.md)).
- `SelectKBest` does not remove columns, so it does not make a learner
  faster; it removes noise. The columns it leaves out are missing values:
  the learner behind has to accept them
  ([which do](../capabilities.md)). It scores numeric columns only, and one
  target: not a multi-label schema.
- `SelectKBest` learns from labels only as a step of the `Pipeline`
  itself, not inside a `Union` or a nested `Chain`.
- Rolling statistics are of the whole stream; per entity, use
  `EntityFeatures`, which has means, lags and differences but not
  variances or quantiles.
