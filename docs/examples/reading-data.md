# Reading data

Every model reads instances from a stream. A stream can come from a file,
from arrays in memory or from a generator; all of them are used in the same
way.

## From a CSV file

The last column is the target, unless you say otherwise. Columns of text
become nominal attributes, and a target of text becomes classes:

```python
import numpy as np

rng = np.random.default_rng(0)
with open("sensors.csv", "w") as f:           # a small file to read back
    f.write("temperature,pressure,state\n")
    for _ in range(2_000):
        t, p = rng.normal(20, 5), rng.normal(1, 0.1)
        f.write(f"{t:.2f},{p:.3f},{'hot' if t > 22 else 'normal'}\n")

from fugaxml.stream import stream_from_file

stream = stream_from_file("sensors.csv")
schema = stream.get_schema()
print(schema.feature_names, schema.get_label_values())
print(stream.next_instance())
```

<!-- output -->
```text
['temperature', 'pressure'] ['hot', 'normal']
LabeledInstance(
    Schema(NoName),
    x=array([20.63 ,  0.987]),
    y_index=1,
    y_label='normal'
)
```

For a numeric target (regression), `stream_from_file("file.csv", target_type="numeric")`.
For a target that is not the last column, `class_index`:

```python
stream = stream_from_file("sensors.csv", class_index=2)
print(stream.get_schema().get_num_attributes(), "attributes")
```

<!-- output -->
```text
2 attributes
```

ARFF files are read by the same function, and carry their own description
of each attribute.

## From NumPy arrays

```python
from fugaxml.stream import NumpyStream

X = rng.normal(size=(1_000, 3))
y = (X[:, 0] + X[:, 1] > 0).astype(int)

stream = NumpyStream(X, y, feature_names=["a", "b", "c"], target_name="positive")
print(stream.get_schema().get_num_attributes(), "attributes,", stream.get_schema().get_num_classes(), "classes")
```

<!-- output -->
```text
3 attributes, 2 classes
```

## From a pandas table

A table is two arrays: the attribute columns and the target column.

```python
import pandas as pd

table = pd.read_csv("sensors.csv")
stream = NumpyStream(
    table[["temperature", "pressure"]].to_numpy(),
    (table["state"] == "hot").to_numpy().astype(int),
    feature_names=["temperature", "pressure"],
)
print(len(table), "rows ->", stream.get_schema().get_num_attributes(), "attributes")
```

<!-- output -->
```text
2000 rows -> 2 attributes
```

## Using a stream

Whatever its source, a stream is read in one of three ways:

```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation

# 1. Instance by instance
model = HoeffdingTree(stream.get_schema())
for instance in stream:
    model.train(instance)

# 2. While it has instances, which also works with endless generators
stream.restart()
seen = 0
while stream.has_more_instances() and seen < 100:
    instance = stream.next_instance()
    seen += 1

# 3. Handing the whole stream to an evaluation
results = prequential_evaluation(stream, HoeffdingTree(stream.get_schema()))
print(f"{results.cumulative.accuracy():.1f} % over {int(results.cumulative.instances_seen)} instances")
```

<!-- output -->
```text
98.8 % over 2000 instances
```

Streams from files and arrays are held in memory. `restart()` goes back to
the first instance.
