# Bring your River, scikit-learn, PySAD and PyOD models

`fugaxml.adapters` wraps a model of another library so that it runs in
FugaxML's streams, pipelines, evaluation and alert stages. You can move
one piece at a time: first the data and the evaluation, then the
transforms, and the model itself when a FugaxML learner does the job.

The adapters import nothing: they call the methods of the object you give
them. Install the library the model comes from.

## 1. A River model

```python
import numpy as np
from river import tree

from fugaxml.adapters import RiverClassifier
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
X = rng.normal(size=(10000, 8))
y = (X[:, 0] * X[:, 1] + X[:, 2] > 0).astype(int)
stream = NumpyStream(X, y)
schema = stream.get_schema()

wrapped = prequential_evaluation(stream, RiverClassifier(schema, tree.HoeffdingTreeClassifier()))
stream.restart()
own = prequential_evaluation(stream, HoeffdingTree(schema))
print("River's tree through the adapter: %.1f" % wrapped.cumulative.accuracy())
print("FugaxML's HoeffdingTree:          %.1f" % own.cumulative.accuracy())
```

<!-- output -->
```text
River's tree through the adapter: 80.8
FugaxML's HoeffdingTree:          80.9
```

River receives each instance as a dict from feature names to values
(categories by name); a missing value is left out of the dict. The class
it is given is the class index. `RiverRegressor` and
`RiverAnomalyDetector` wrap the other two kinds of River model.

## 2. A scikit-learn estimator with `partial_fit`

Any estimator with `partial_fit`. It is told every class of the schema at
the first fit. Most scikit-learn estimators need scaled inputs without
missing values: put FugaxML's transforms in front.

```python
from sklearn.linear_model import SGDClassifier

from fugaxml.adapters import SKLearnClassifier
from fugaxml.preprocessing import Imputer, Pipeline, StandardScaler

stream.restart()
model = Pipeline(schema, Imputer, StandardScaler, lambda s: SKLearnClassifier(s, SGDClassifier(loss="log_loss", random_state=0), batch_size=16))
results = prequential_evaluation(stream, model)
print("SGDClassifier behind FugaxML's transforms: %.1f" % results.cumulative.accuracy())
```

<!-- output -->
```text
SGDClassifier behind FugaxML's transforms: 72.8
```

`batch_size` instances are learned per call to `partial_fit`; `predict`
is None until the first one. `SKLearnRegressor` is the same for
regression.

## 3. A PySAD detector

```python
from pysad.models import HalfSpaceTrees as PySADHalfSpaceTrees

from fugaxml.adapters import PySADDetector
from fugaxml.anomaly import HalfSpaceTrees
from fugaxml.evaluation import prequential_evaluation_anomaly

readings = rng.random(size=(10000, 4))
anomalous = (rng.random(10000) < 0.01).astype(int)
readings[anomalous == 1] = readings[anomalous == 1] * 0.15 + 0.9
stream = NumpyStream(readings, anomalous)
schema = stream.get_schema()

np.random.seed(0)                                   # PySAD draws from NumPy's global generator
theirs = PySADDetector(schema, PySADHalfSpaceTrees(feature_mins=np.zeros(4), feature_maxes=np.ones(4)))
print("PySAD's half-space trees through the adapter: AUC %.3f" % prequential_evaluation_anomaly(stream, theirs).cumulative.auc())
stream.restart()
print("FugaxML's HalfSpaceTrees:                     AUC %.3f" % prequential_evaluation_anomaly(stream, HalfSpaceTrees(schema)).cumulative.auc())
```

<!-- output -->
```text
PySAD's half-space trees through the adapter: AUC 0.858
FugaxML's HalfSpaceTrees:                     AUC 0.955
```

## 4. A PyOD detector, and alerts

PyOD models learn from a batch. `PyODDetector` keeps the last
`window_size` instances and fits the model again every `refit_every`.
Like any detector, it composes with the calibrators and thresholds of
`fugaxml.alerts`:

```python
from pyod.models.iforest import IForest

from fugaxml.adapters import PyODDetector
from fugaxml.alerts import ConformalScoreCalibrator, StaticThreshold, incident_metrics
from fugaxml.core import Instance

pipeline = PyODDetector(schema, IForest(random_state=0), window_size=1000, refit_every=500) | ConformalScoreCalibrator(1000) | StaticThreshold(0.99)
alerts = [pipeline.update(Instance(schema, x)).alert for x in readings]
found = incident_metrics(alerts, anomalous)
print("alerts:", sum(alerts), "- anomalies:", int(anomalous.sum()))
print({key: found[key] for key in ("incidents", "detected", "false_alarm_episodes")})
```

<!-- output -->
```text
alerts: 110 - anomalies: 118
{'incidents': 115, 'detected': 50, 'false_alarm_episodes': 59}
```

The score is 0 until the first fit.

## Moving in steps

1. **Data and evaluation.** Keep the model; read your tables with
   [the streams for pandas, Polars, Arrow and Parquet](data-sources.md)
   and evaluate with `prequential_evaluation` or `DelayedLabels`.
2. **Transforms.** Replace preprocessing with FugaxML's
   [incremental transforms](feature-engineering.md) in a `Pipeline`.
3. **The model.** Compare the wrapped model with a FugaxML learner on
   your stream, as in steps 1 and 3, and switch when it is as good.
   [The measurements](../reports/2026-12-27-data-integration.md) have the
   cost of each adapter next to its FugaxML counterpart.

## Limits

- A wrapped model runs at its own speed, in Python, one instance per
  call: the loops of the Rust core do not apply to it.
- The adapters go one way: they bring other models into FugaxML, not
  FugaxML's learners into River or scikit-learn.
- A wrapped model is saved with `pickle` only if the model itself can be;
  FugaxML's own checkpoint formats do not cover it.
- `PyODDetector` pays a full fit every `refit_every` instances.
- scikit-learn transformers and clusterers are not wrapped.
