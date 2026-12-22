# Pipelines and data read as it arrives

Readings from several machines, with gaps and a category, turned into
features and learned from as they come: transforms that update themselves,
a pipeline that keeps predictions honest when labels are late, and files
and sources that are never loaded whole.

## The data

Three machines report a temperature and a pressure at their own pace. A
machine is about to fail when its temperature has risen over its last
readings, which no single reading shows. Some pressures are missing.

```python
import numpy as np

np.set_printoptions(suppress=True)
rng = np.random.default_rng(0)
n = 6_000
machine = rng.integers(0, 3, n)
minute = np.cumsum(rng.exponential(1.0, n))
kind = rng.integers(0, 2, n)                                   # 0 = pump, 1 = fan
temperature, level = np.empty(n), [60.0, 70.0, 80.0]
for i in range(n):
    level[machine[i]] += rng.normal(0, 1.0)
    level[machine[i]] += 0.05 * ([60.0, 70.0, 80.0][machine[i]] - level[machine[i]])
    temperature[i] = level[machine[i]]
pressure = rng.normal(3, 0.5, n)
pressure[rng.random(n) < 0.1] = np.nan
rise = np.zeros(n)
last = {}
for i in range(n):                                             # the rise over the last three readings of the same machine
    history = last.setdefault(machine[i], [])
    rise[i] = temperature[i] - history[-3] if len(history) >= 3 else 0.0
    history.append(temperature[i])
fails = (rise > 1.5).astype(int)
X = np.column_stack([machine, minute, kind, temperature, pressure])
print(f"{n} readings, {fails.mean():.1%} before a failure, {np.isnan(pressure).mean():.1%} of the pressures missing")
```

<!-- output -->
```text
6000 readings, 17.8% before a failure, 10.1% of the pressures missing
```

## Transforms

A transform has `update(x)`, called once per reading, which takes the
values in and returns their new form, and `transform(x)`, which returns
the form without changing anything. Its `schema` describes what it
returns.

```python
from fugaxml.preprocessing import Imputer, OneHotEncoder, StandardScaler
from fugaxml.stream import Schema

schema = Schema(["machine", "minute", "kind", "temperature", "pressure"], ["ok", "fails"], {"kind": ["pump", "fan"]})

imputer, scaler, encoder = Imputer(schema), StandardScaler(schema), OneHotEncoder(schema)
for x in X[:500]:
    scaler.update(imputer.update(x))
row = np.array([1.0, 510.0, 1.0, 72.5, np.nan])
print("imputed:", np.round(imputer.transform(row), 2))
print("scaled: ", np.round(scaler.transform(imputer.transform(row)), 2))
print("encoded:", encoder.transform(row), encoder.schema.feature_names)
print("unknown kind:", encoder.transform(np.array([1.0, 510.0, 7.0, 72.5, 3.0])))
```

<!-- output -->
```text
imputed: [  1.   510.     1.    72.5    3.03]
scaled:  [-0.08  1.8   1.    0.17  0.01]
encoded: [  1.  510.    0.    1.   72.5   nan] ['machine', 'minute', 'kind=pump', 'kind=fan', 'temperature', 'pressure']
unknown kind: [  1.  510.    0.    0.   72.5   3. ]
```

- `Imputer` fills a missing number with the mean of the values seen so
  far, and a missing category with the most frequent one so far.
- `StandardScaler` subtracts the mean and divides by the standard deviation
  of the values seen so far, the current one included. Nominal columns
  pass unchanged.
- `OneHotEncoder` gives one 0/1 column per category. A value that is not
  one of the categories of the schema gives zeros in all of them.

## Features from the past of each machine

`EntityFeatures` keeps the last readings of every machine and adds, after
the original columns, what you ask for. Two machines whose readings are
interleaved get exactly what each would get alone.

```python
from fugaxml.preprocessing import EntityFeatures

past = EntityFeatures(schema, values=["temperature"], entity="machine", time="minute",
                      lags=[1], differences=[3], windows=[5], ewma=[0.3], elapsed=True, max_entities=1_000)
print(past.schema.feature_names[5:])
for x in X[:6]:
    print(int(x[0]), np.round(past.update(x)[5:], 2))
print("machines remembered:", past.entities)
```

<!-- output -->
```text
['temperature_lag1', 'temperature_diff3', 'temperature_mean5', 'temperature_ewma0.3', 'minute_elapsed']
2 [  nan   nan 80.87 80.87   nan]
1 [  nan   nan 69.76 69.76   nan]
1 [69.76   nan 69.06 69.34  0.28]
0 [  nan   nan 60.88 60.88   nan]
0 [60.88   nan 61.09 61.01  0.06]
0 [61.3    nan 60.93 60.89  2.29]
machines remembered: 3
```

| Option | Column added | Meaning |
|---|---|---|
| `lags=[k]` | `v_lagk` | the value `k` readings before |
| `differences=[k]` | `v_diffk` | this value minus the one `k` readings before |
| `windows=[w]` | `v_meanw` | mean of the last `w` readings, this one included |
| `ewma=[a]` | `v_ewmaa` | exponentially weighted mean with factor `a`, this one included |
| `elapsed=True` | `<time>_elapsed` | time since the previous reading |

What is not known yet is NaN. Memory is bounded:

- `max_entities` (10,000 by default): beyond it the machine seen longest
  ago is forgotten (`evicted` counts them). Each machine costs the
  readings its features need: the longest lag, difference or window.
- `max_idle`: a machine without readings for longer than that starts again
  from nothing (`expired`).
- A reading older than the last one of its machine cannot be placed in a
  history that has moved on. With `late="missing"` (default) its features
  are NaN and the history is left alone (`late_readings` counts them);
  with `late="error"` it raises.

## A pipeline is a learner

`Pipeline(schema, step, ..., learner)` chains transforms in front of a
learner. Each step is a class, or a function that takes the schema it
will receive; the learner is built with the schema the transforms produce.

```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.preprocessing import Pipeline, Select
from fugaxml.stream import IterableStream


def features(schema):
    return EntityFeatures(schema, values=["temperature"], entity="machine", time="minute", differences=[1, 3], windows=[5])


def build():
    return Pipeline(schema, features, Imputer, StandardScaler, OneHotEncoder, HoeffdingTree)


stream = IterableStream(schema, [(X, fails)])                  # the arrays, with the schema declared above
with_past = prequential_evaluation(stream, build())
alone = prequential_evaluation(stream, Pipeline(schema, Imputer, StandardScaler, OneHotEncoder, HoeffdingTree))
print(f"with the past of each machine: accuracy {with_past.cumulative.accuracy():.1f}, kappa {with_past.cumulative.kappa():.1f}")
print(f"each reading on its own:       accuracy {alone.cumulative.accuracy():.1f}, kappa {alone.cumulative.kappa():.1f}")
print(build())
```

<!-- output -->
```text
with the past of each machine: accuracy 99.0, kappa 96.3
each reading on its own:       accuracy 82.1, kappa 0.5
Pipeline(EntityFeatures, Imputer, StandardScaler, OneHotEncoder, HoeffdingTree)
```

`Select(schema, columns)` keeps some columns, `Chain(schema, step, ...)`
makes one transform of several, and `Union(schema, step, ...)` puts the
outputs of several transforms side by side.

## Labels that arrive later

Whether a machine failed is known later. The pipeline updates its
transforms once per reading, when it is first seen, and predicts from the
features computed at that moment. When the label arrives, the learner
trains on those same features, not on ones recomputed after the machine
has reported again. `DelayedLabels` does this without anything from you.

```python
from fugaxml.core import Instance
from fugaxml.evaluation import DelayedLabels

model = build()
session = DelayedLabels(model, schema, max_pending=2_000)
for i, x in enumerate(X):
    session.predict(i, Instance.from_array(schema, x))        # features of this moment, kept with the reading
    if i >= 300:
        session.label(i - 300, fails[i - 300])                 # the label of 300 readings ago
print(f"accuracy {session.evaluator.accuracy():.1f} over {session.labelled} labelled readings, {session.pending} waiting")
print("machines remembered:", model.transforms[0].entities, "| late readings:", model.transforms[0].late_readings)
```

<!-- output -->
```text
accuracy 97.7 over 5700 labelled readings, 300 waiting
machines remembered: 3 | late readings: 0
```

In a loop of your own, `prediction, context = model.predict_with_context(instance)`
and later `model.train(labelled, context=context)` do the same. Each
waiting reading then also keeps its features: 8 bytes per column of the
pipeline's output.

## A file larger than memory

`CSVChunkStream` reads a CSV file a few rows at a time. The schema is
declared, not inferred from the data: classes and categories are encoded
by their position in the schema, so the encoding is the same in every
chunk, also in one where a single class appears.

```python
from fugaxml.stream import CSVChunkStream

with open("readings.csv", "w") as f:
    f.write("machine,minute,kind,temperature,pressure,note,state\n")
    for x, y in zip(X, fails):
        cell = "" if np.isnan(x[4]) else f"{x[4]:.3f}"
        f.write(f"{int(x[0])},{x[1]:.3f},{['pump', 'fan'][int(x[2])]},{x[3]:.3f},{cell},free text,{['ok', 'fails'][y]}\n")

declared = Schema(["machine", "minute", "kind", "temperature", "pressure"], ["ok", "fails"], {"kind": ["pump", "fan"]}, target_name="state")
file = CSVChunkStream("readings.csv", declared, chunk_size=500)
from_file = prequential_evaluation(file, Pipeline(declared, features, Imputer, StandardScaler, OneHotEncoder, HoeffdingTree))
print(f"{from_file.cumulative.get_instances_seen()} rows read in chunks of 500, accuracy {from_file.cumulative.accuracy():.1f}")
```

<!-- output -->
```text
6000 rows read in chunks of 500, accuracy 99.0
```

Columns of the file that the schema does not name (`note` here) are
skipped. Empty cells, `?`, `NA` and `NaN` are missing values. A category
that the schema does not list is read as missing (`unknown="error"` makes
it an error); a class that the schema does not list is always an error. A
regression schema reads a numeric target.

## Any source, read once

`IterableStream(schema, source)` reads from anything that yields
instances, `(x, y)` pairs or `(X, y)` chunks: a generator, a queue, a
database cursor. Nothing is read ahead and nothing is kept.

```python
from fugaxml.regressor import FIMTDD

numbers = Schema(["machine", "minute", "temperature"], None)


def sensor():                                                  # a source that cannot be read twice
    for x in X:
        yield x[[0, 1, 3]], x[3] + rng.normal(0, 0.1)          # predict the temperature of the reading


def report(metrics):
    print(f"after {metrics['instances']:.0f}: MAE {metrics['mae']:.2f}")


results = prequential_evaluation(
    IterableStream(numbers, sensor()),
    Pipeline(numbers, lambda s: EntityFeatures(s, values=["temperature"], entity="machine", lags=[1]),
             lambda s: Select(s, ["temperature_lag1"]), Imputer, FIMTDD),
    window_size=2_000, on_window=report, max_windows=2)
print("predictions kept:", results.predictions(), "| rows of metrics kept:", len(results.windowed.result_windows))
```

<!-- output -->
```text
after 2000: MAE 1.67
after 4000: MAE 0.81
after 6000: MAE 0.78
predictions kept: None | rows of metrics kept: 2
```

- `on_window(metrics)` receives the windowed metrics every `window_size`
  instances, as soon as they are computed.
- `max_windows` keeps only the last rows of metrics in the evaluators.
- Predictions and targets are kept only with `store_predictions=True` and
  `store_y=True`.

A Parquet file is read the same way, with `pyarrow` (not a dependency of
FugaxML):

<!-- skip -->
```python
import pyarrow.parquet as parquet


def batches(path):
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=10_000):
        yield np.column_stack([batch.column(name).to_numpy() for name in schema.feature_names]), batch.column("state").to_numpy()


stream = IterableStream(schema, batches("readings.parquet"))
```

## Limits

- A pipeline is evaluated by the Python loop, also when its learner has a
  fast path in the Rust core. The transforms themselves run in the core.
- Transforms do not use the label: there is no supervised transform
  (target encoding, feature selection by relevance).
- `EntityFeatures` identifies the entity and the time by columns of the
  instance, as numbers. Histories are per entity and in arrival order.
- `CSVChunkStream` reads one target column: no multi-label files.
- The state of a pipeline can be pickled; saving a whole session with its
  waiting readings is not there yet.
