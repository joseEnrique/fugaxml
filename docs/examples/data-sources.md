# Streams from pandas, Polars, Arrow and Parquet

FugaxML reads the tables you already have. Every source gives the same
instances as the others for the same data, so a model evaluated on a
pandas frame today can read a Parquet file larger than memory tomorrow
without other changes. None of these packages is installed by FugaxML:
install the one you use (`pip install pandas`, `polars`, `pyarrow`).

## 1. A pandas DataFrame

Name the target column; the schema is read from the frame. Numeric and
boolean columns are numeric features, the others are nominal, and missing
values stay missing.

```python
import numpy as np
import pandas as pd

from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import PandasStream

rng = np.random.default_rng(0)
n = 20000
frame = pd.DataFrame({
    "temperature": rng.normal(70, 5, n),
    "vibration": rng.normal(1, 0.2, n),
    "site": rng.choice(["north", "south", "east"], n),
})
frame["failure"] = np.where((frame.temperature > 74) & (frame.site != "east"), "yes", "no")
frame.loc[rng.random(n) < 0.02, "vibration"] = np.nan          # some readings are missing

stream = PandasStream(frame, target="failure")
schema = stream.get_schema()
print("features:", schema.feature_names)
print("nominal:", schema.get_nominal_attributes(), "- classes:", schema.get_label_values())
results = prequential_evaluation(stream, HoeffdingTree(schema))
print("instances: %d  accuracy: %.1f" % (results.cumulative.instances_seen, results.cumulative.accuracy()))
```

<!-- output -->
```text
features: ['temperature', 'vibration', 'site']
nominal: {'site': ['east', 'north', 'south']} - classes: ['no', 'yes']
instances: 20000  accuracy: 99.8
```

`target_type="numeric"` makes it a regression stream, and
`features=[...]` chooses the columns.

## 2. Polars and Arrow

The same call with a Polars `DataFrame` or an Arrow table. The instances
are identical.

```python
import polars as pl
import pyarrow as pa

from fugaxml.stream import ArrowStream, PolarsStream

table = pa.Table.from_pandas(frame)
for name, other in (("polars", PolarsStream(pl.from_pandas(frame), target="failure")), ("arrow", ArrowStream(table, target="failure"))):
    stream.restart()
    same = all(np.array_equal(a.x, b.x, equal_nan=True) and a.y_index == b.y_index for a, b in zip(stream, other))
    print(name, "- same schema:", other.get_schema() == schema, "- same instances:", same)
```

<!-- output -->
```text
polars - same schema: True - same instances: True
arrow - same schema: True - same instances: True
```

`ArrowStream` also takes a `RecordBatch`, a list of batches, or a reader
that yields batches as they arrive. A reader can be read only once, so it
needs the schema instead of `target`:

```python
reader = table.to_reader(max_chunksize=5000)                  # stands for a Flight or IPC reader
print("from a reader:", sum(1 for _ in ArrowStream(reader, schema=schema)), "instances, one batch in memory at a time")
```

<!-- output -->
```text
from a reader: 20000 instances, one batch in memory at a time
```

## 3. A Parquet file larger than memory

`ParquetStream` reads `batch_size` rows at a time and only the columns of
the schema.

```python
import pyarrow.parquet as pq

from fugaxml.stream import ParquetStream

pq.write_table(table, "readings.parquet")
stream = ParquetStream("readings.parquet", schema=schema, batch_size=5000)
results = prequential_evaluation(stream, HoeffdingTree(schema))
print("instances: %d  accuracy: %.1f" % (results.cumulative.instances_seen, results.cumulative.accuracy()))
```

<!-- output -->
```text
instances: 20000  accuracy: 99.8
```

Without a schema (`ParquetStream("readings.parquet", target="failure")`)
it is read from the file first, with one pass over the columns it needs.

## 4. Categories the schema does not know

With a schema of your own, a value of a nominal column that the schema
does not declare is handled the same way by every source: it becomes a
missing value (`unknown="missing"`, the default) or it raises
(`unknown="error"`). A class the schema does not declare always raises.

```python
from fugaxml.stream import Schema

two_sites = Schema(["temperature", "vibration", "site"], ["no", "yes"], {"site": ["north", "south"]}, "failure")   # no "east"
stream = PandasStream(frame, schema=two_sites)
site = np.array([instance.x[2] for instance in stream])
print("missing in 'site':", int(np.isnan(site).sum()), "- rows with east:", int((frame.site == "east").sum()))
try:
    PandasStream(frame, schema=two_sites, unknown="error")
except ValueError as error:
    print("unknown='error':", error)
```

<!-- output -->
```text
missing in 'site': 6678 - rows with east: 6678
unknown='error': column 'site': 'east' is not one of the categories of the schema
```

What a learner does with a missing value is in
[What each learner supports](../capabilities.md); an `Imputer` in front
replaces it.

## 5. An asynchronous source

`AsyncIterableStream` reads a source that is awaited: an async generator,
a websocket, the consumer of an asyncio client. It yields instances,
`(x, y)` pairs or `(X, y)` chunks.

```python
import asyncio

from fugaxml.stream import AsyncIterableStream

small = Schema(["temperature", "vibration"], ["no", "yes"], None, "failure")


async def readings():
    for row in frame.dropna().head(3000).itertuples():
        await asyncio.sleep(0)                                 # where a real source would wait for the network
        yield np.array([row.temperature, row.vibration]), row.failure


async def run():
    learner, right, stream = HoeffdingTree(small), 0, AsyncIterableStream(small, readings())
    async for instance in stream:
        right += learner.predict(instance) == instance.y_index
        learner.train(instance)
    return stream.position, right


count, right = asyncio.run(run())
print("instances: %d  accuracy: %.1f" % (count, 100 * right / count))
```

<!-- output -->
```text
instances: 3000  accuracy: 93.3
```

The evaluation functions are synchronous: with an asynchronous source,
write the loop as above.

## Limits

- `PandasStream` and `PolarsStream` encode the frame once into arrays: the
  frame has to fit in memory twice while they are built, and later changes
  to it are not seen. For data larger than memory use `ParquetStream` or
  an Arrow reader.
- A Polars `LazyFrame` has to be collected first.
- Reading the schema from the data sorts the categories; two files with
  different categories give different schemas. For data that arrives in
  parts, write the schema once and pass it.
- Dates, lists and nested columns are not converted: select or convert
  them before.
