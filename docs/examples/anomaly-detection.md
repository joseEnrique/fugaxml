# Anomaly detection

An anomaly detector learns what normal instances look like and gives each
new one a score: the higher, the stranger. It does not need labels to learn;
labels are only used here to measure how well it does.

## A stream with a few anomalies

Normal points close to the centre of the unit square, and 2 % of points
anywhere in it. The attributes are between 0 and 1, which is what
`HalfSpaceTrees` expects; scale yours first if they are not.


```python
import numpy as np

from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
n = 10_000
is_anomaly = rng.random(n) < 0.02
X = np.clip(rng.normal(0.5, 0.05, size=(n, 4)), 0, 1)
X[is_anomaly] = rng.uniform(0, 1, size=(is_anomaly.sum(), 4))

stream = NumpyStream(X, is_anomaly.astype(int), target_name="anomaly")   # class 1 is the anomaly
schema = stream.get_schema()
print(f"{is_anomaly.sum()} anomalies among {n} instances")
```

<!-- output -->
```text
190 anomalies among 10000 instances
```

## Scoring instances

Like a classifier, a detector has `train`; instead of `predict` you ask for
`score_instance`:

```python
from fugaxml.anomaly import HalfSpaceTrees

detector = HalfSpaceTrees(schema)
scores = []
for instance in stream:
    scores.append(detector.score_instance(instance))
    detector.train(instance)
scores = np.array(scores)

print(f"mean score of normal instances:    {scores[1000:][~is_anomaly[1000:]].mean():.2f}")
print(f"mean score of anomalous instances: {scores[1000:][is_anomaly[1000:]].mean():.2f}")
```

<!-- output -->
```text
mean score of normal instances:    0.81
mean score of anomalous instances: 1.00
```

The first instances are left out of the means: the detector has seen too
little to judge them.

`detector.score_then_train(instance)` does both steps in one call and
returns the same score; it is faster, because scoring and learning share
part of their work.

`RobustRandomCutForest`, `StreamingIsolationForest` and `StreamRHF`, the
slowest detectors, accept `number_of_jobs` (`-1` for all cores). It is used
when a whole stream is evaluated, as in the next section, and the scores
are the same with any number of threads.

## Measuring it

The area under the ROC curve (AUC) is the chance that an anomaly gets a
higher score than a normal instance: 0.5 is guessing, 1 is perfect.
`prequential_evaluation_anomaly` computes it over the stream:

```python
from fugaxml.anomaly import OnlineIsolationForest, RobustRandomCutForest
from fugaxml.evaluation import prequential_evaluation_anomaly

for detector in (HalfSpaceTrees(schema), OnlineIsolationForest(schema), RobustRandomCutForest(schema)):
    results = prequential_evaluation_anomaly(stream, detector, window_size=2_000)
    print(f"{type(detector).__name__:<24} AUC {results.cumulative.auc():.3f}   {results.wallclock():.2f} s")
```

<!-- output -->
```text
HalfSpaceTrees           AUC 0.969   0.06 s
OnlineIsolationForest    AUC 0.987   0.06 s
RobustRandomCutForest    AUC 0.993   4.49 s
```

## Raising alarms

A score becomes an alarm with a threshold. A simple one that follows the
stream is a high quantile of the recent scores:

```python
from collections import deque

detector = HalfSpaceTrees(schema)
recent, alarms, caught = deque(maxlen=1_000), 0, 0
stream.restart()
for i, instance in enumerate(stream):
    score = detector.score_instance(instance)
    if len(recent) == recent.maxlen and score > np.quantile(recent, 0.98):
        alarms += 1
        caught += is_anomaly[i]
    recent.append(score)
    detector.train(instance)

print(f"{alarms} alarms, {caught} of them true anomalies, out of {is_anomaly[1000:].sum()} anomalies after the first 1,000 instances")
```

<!-- output -->
```text
194 alarms, 155 of them true anomalies, out of 166 anomalies after the first 1,000 instances
```
