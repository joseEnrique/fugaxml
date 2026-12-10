# Saving and loading models

A model that has learned from a stream can be written to a file and read
back, to keep learning or to predict elsewhere.

```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.stream.generator import SEA

stream = SEA()
schema = stream.get_schema()
model = HoeffdingTree(schema)
for _ in range(5_000):
    model.train(stream.next_instance())

model.save("tree.fxm")
```

`load` returns the model as it was:

```python
import os

from fugaxml.classifier import load

restored = load("tree.fxm")
print(type(restored).__name__, f"{os.path.getsize('tree.fxm'):,} bytes")

test = [stream.next_instance() for _ in range(1_000)]
same = sum(model.predict(i) == restored.predict(i) for i in test)
print(f"{same} of 1,000 predictions are the same")
```

<!-- output -->
```text
HoeffdingTree 2,901 bytes
1000 of 1,000 predictions are the same
```

## It keeps learning

A loaded model is a full model, not a frozen copy:

```python
before = sum(restored.predict(i) == i.y_index for i in test)
for _ in range(20_000):
    restored.train(stream.next_instance())
after = sum(restored.predict(i) == i.y_index for i in test)
print(f"correct on the same 1,000 instances: {before} before, {after} after 20,000 more")
```

<!-- output -->
```text
correct on the same 1,000 instances: 871 before, 878 after 20,000 more
```

## pickle and copies

Models also work with `pickle` and `copy.deepcopy`, for example to send one
to another process or to keep a snapshot before a risky change:

```python
import copy
import pickle

snapshot = copy.deepcopy(model)
data = pickle.dumps(model)
print(f"{len(data):,} bytes pickled;", "snapshot predicts the same:", snapshot.predict(test[0]) == model.predict(test[0]))
```

<!-- output -->
```text
2,901 bytes pickled; snapshot predicts the same: True
```

## Checkpoints while the stream runs

Saving every so often lets a long-running job restart where it was:

```python
model = HoeffdingTree(schema)
for n in range(1, 10_001):
    model.train(stream.next_instance())
    if n % 2_500 == 0:
        model.save("checkpoint.fxm")
        print(f"checkpoint at {n}")
```

<!-- output -->
```text
checkpoint at 2500
checkpoint at 5000
checkpoint at 7500
checkpoint at 10000
```

Write to a temporary name and rename it if a crash in the middle of a save
would be a problem.
