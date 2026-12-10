# Concept drift

On a stream the relation between attributes and target can change: what the
model learned stops being true. This page builds a stream that changes,
shows what it does to a model, and how to detect and survive it.

## A stream that changes

`DriftStream` joins concepts with drifts between them. `SineGenerator`
labels a point by whether it is under a sine curve; its second function is
the first with the two classes exchanged. Here the stream goes from one to
the other abruptly at instance 10,000:

```python
from fugaxml.stream.drift import AbruptDrift, DriftStream
from fugaxml.stream.generator import SineGenerator

stream = DriftStream(stream=[
    SineGenerator(classification_function=1),
    AbruptDrift(position=10_000),
    SineGenerator(classification_function=2),
])
schema = stream.get_schema()
print(stream.get_num_drifts(), "drift, at", [drift.position for drift in stream.get_drifts()])
```

<!-- output -->
```text
1 drift, at [10000]
```

## What it does to a model

Accuracy per window of 2,000 instances, for a tree that only grows and for
two models built to adapt:

```python
from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingAdaptiveTree, HoeffdingTree
from fugaxml.evaluation import prequential_evaluation_multiple_learners

models = {
    "Hoeffding Tree": HoeffdingTree(schema),
    "Hoeffding Adaptive Tree": HoeffdingAdaptiveTree(schema),
    "Adaptive Random Forest": AdaptiveRandomForestClassifier(schema, ensemble_size=10),
}
results = prequential_evaluation_multiple_learners(stream, models, max_instances=20_000, window_size=2_000)

print("instances  " + "  ".join(f"{name:>23}" for name in models))
tables = [r.windowed.metrics_per_window() for r in results.values()]
for row in range(len(tables[0])):
    print(f"{int(tables[0]['instances'][row]):>9}  " + "  ".join(f"{table['accuracy'][row]:>23.1f}" for table in tables))
```

<!-- output -->
```text
instances           Hoeffding Tree  Hoeffding Adaptive Tree   Adaptive Random Forest
     2000                     93.0                     93.3                     94.0
     4000                     97.0                     96.5                     97.9
     6000                     98.0                     98.0                     98.4
     8000                     97.5                     97.8                     98.2
    10000                     97.9                     98.8                     98.8
    12000                     36.8                     77.0                     93.4
    14000                     54.2                     97.5                     98.5
    16000                     68.8                     97.4                     98.7
    18000                     81.6                     98.2                     98.6
    20000                     94.0                     98.2                     99.0
```

The window that ends at 12,000 is where the change hits. The plain tree
keeps predicting the old concept and takes the rest of the stream to recover;
the adaptive models notice and replace what they had learned.

## Detecting a change

A drift detector reads one number at a time and says when its mean has
changed. The usual number is the model's error, 0 or 1:

```python
from fugaxml.drift.detectors import ADWIN

stream.restart()
model = HoeffdingTree(schema)
detector = ADWIN()

for n in range(1, 20_001):
    instance = stream.next_instance()
    error = model.predict(instance) != instance.y_index
    detector.add_element(float(error))
    if detector.detected_change():
        print(f"change detected at instance {n}")
    model.train(instance)
```

<!-- output -->
```text
change detected at instance 10048
change detected at instance 10080
change detected at instance 10176
```

## Reacting to it

The simplest reaction is to start a new model when the detector fires:

```python
stream.restart()
model, detector = HoeffdingTree(schema), ADWIN()

correct_after = 0
for n in range(1, 20_001):
    instance = stream.next_instance()
    hit = model.predict(instance) == instance.y_index
    correct_after += hit and 10_000 < n <= 12_000
    detector.add_element(float(not hit))
    if detector.detected_change():
        model = HoeffdingTree(schema)       # forget the old concept
    model.train(instance)
print(f"accuracy in the 2,000 instances after the drift: {correct_after / 2_000:.1%}")
```

<!-- output -->
```text
accuracy in the 2,000 instances after the drift: 91.1%
```

Compare it with the plain tree in the same window of the table above.
`AdaptiveRandomForestClassifier`, `HoeffdingAdaptiveTree` and the other
adaptive models do this inside, per tree or per branch, so you rarely need to
write it yourself.

## Other detectors and other drifts

Every detector has the same two methods. They differ in how fast they react
and how often they fire without reason; here the error rate changes at
position 2,000, so a detection before it is a false alarm:

```python
import numpy as np

from fugaxml.drift.detectors import DDM, PageHinkley

rng = np.random.default_rng(1)
errors = np.concatenate([rng.random(2_000) < 0.1, rng.random(2_000) < 0.4]).astype(float)   # the error rate jumps at 2,000

for detector in (ADWIN(), DDM(), PageHinkley()):
    found = []
    for i, error in enumerate(errors):
        detector.add_element(error)
        if detector.detected_change():
            found.append(i)
    print(f"{type(detector).__name__:<12} detections at {found}")
```

<!-- output -->
```text
ADWIN        detections at [2079, 2111, 2367]
DDM          detections at [39, 263, 2061]
PageHinkley  detections at [2152]
```

A drift can also be gradual: for `width` instances the two concepts are
mixed.

```python
from fugaxml.stream.drift import GradualDrift

gradual = DriftStream(stream=[
    SineGenerator(classification_function=1),
    GradualDrift(position=10_000, width=2_000),
    SineGenerator(classification_function=2),
])
print(gradual.get_num_drifts(), "gradual drift over", gradual.get_drifts()[0].width, "instances")
```

<!-- output -->
```text
1 gradual drift over 2000 instances
```

To detect a change in the inputs themselves, without labels, see the data
drift detectors in `fugaxml.drift.data_drift`.
