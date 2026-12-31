# Coming from River

River and FugaxML do the same job (learn from one instance at a time)
with a different shape of data. In River an instance is a dict and a
model discovers the features as they arrive. In FugaxML a **schema** says
once which features exist, and an instance is a row of numbers that
follows it; that is what lets the Rust core run the whole loop.

This page runs the same task in both and gives the names to change. It
needs River installed (`pip install river`); the outputs below are from
River 0.27.0.

## 1. The same loop in both

In River:

```python
import numpy as np
from river import metrics, tree

rng = np.random.default_rng(0)
X = rng.normal(size=(20000, 6))
y = (X[:, 0] * X[:, 1] + X[:, 2] > 0).astype(int)
names = ["a", "b", "c", "d", "e", "f"]

model, metric = tree.HoeffdingTreeClassifier(), metrics.Accuracy()
for row, label in zip(X, y):
    x = dict(zip(names, row))
    metric.update(label, model.predict_one(x))     # first predict
    model.learn_one(x, label)                      # then learn
print(f"River: {100 * metric.get():.1f} %")
```

<!-- output -->
```text
River: 81.1 %
```

In FugaxML, instance by instance:

```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.core import LabeledInstance
from fugaxml.evaluation import ClassificationEvaluator
from fugaxml.stream import Schema

schema = Schema(names, ["0", "1"])
model, evaluator = HoeffdingTree(schema), ClassificationEvaluator(schema)
for row, label in zip(X, y):
    instance = LabeledInstance.from_array(schema, row, int(label))
    evaluator.update(instance.y_index, model.predict(instance))
    model.train(instance)
print(f"FugaxML: {evaluator.accuracy():.1f} %")
```

<!-- output -->
```text
FugaxML: 81.7 %
```

The two trees are the same algorithm with different defaults, so the
numbers are close and not equal.

And the way you would write it: give the data as a stream and let the
core run the loop.

```python
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream

results = prequential_evaluation(NumpyStream(X, y, feature_names=names), HoeffdingTree(schema))
print(f"FugaxML: {results.cumulative.accuracy():.1f} %, same loop inside the core")
```

<!-- output -->
```text
FugaxML: 81.7 %, same loop inside the core
```

| River | FugaxML |
|---|---|
| `x = {"a": 1.0, "b": 2.0}` | `Schema(["a", "b"], classes)` once, then `Instance.from_array(schema, row)` |
| `model.learn_one(x, y)` | `model.train(instance)` |
| `model.predict_one(x)` | `model.predict(instance)` (a class index; `schema.get_label_values()` has the names) |
| `model.predict_proba_one(x)` | `model.predict_proba(instance)` (an array, one value for each class) |
| `detector.score_one(x)` | `detector.score_instance(instance)` |
| `evaluate.progressive_val_score(dataset, model, metric)` | `prequential_evaluation(stream, model)` |
| `metrics.Accuracy()`, `metrics.MAE()` | `ClassificationEvaluator(schema)`, `RegressionEvaluator(schema)`: every metric at once, in percent |
| `scaler \| model` | `Pipeline(schema, StandardScaler, HoeffdingTree)` |
| a feature that appears later | not possible: the schema is fixed. A nominal value the schema does not declare is treated as missing ([reading data](reading-data.md)) |
| a missing key in the dict | `nan` in the row |

## 2. Rows that are dicts

If your source yields dicts, turn each into a row with the schema's order.
A stream over any iterable does not hold the data in memory:

```python
from fugaxml.stream import IterableStream

records = ({"a": r[0], "b": r[1], "c": r[2], "d": r[3], "e": r[4], "f": r[5], "label": int(v)} for r, v in zip(X, y))
rows = (([record.get(name, float("nan")) for name in names], record["label"]) for record in records)
results = prequential_evaluation(IterableStream(schema, rows), HoeffdingTree(schema))
print(f"{results.cumulative.accuracy():.1f} % over {results.cumulative.get_instances_seen():,} dicts")
```

<!-- output -->
```text
81.7 % over 20,000 dicts
```

[Streams from tables and other sources](data-sources.md) has the streams
over pandas, Polars, Arrow and Parquet.

## 3. Drift detectors

```python
from river import drift as river_drift

from fugaxml.drift.detectors import ADWIN

values = np.concatenate([rng.normal(0.2, 0.1, 2000), rng.normal(0.6, 0.1, 2000)])

theirs = river_drift.ADWIN()
ours = ADWIN()
found = {"River": [], "FugaxML": []}
for i, value in enumerate(values):
    theirs.update(value)
    if theirs.drift_detected:
        found["River"].append(i)
    ours.add_element(value)
    if ours.detected_change():
        found["FugaxML"].append(i)
print(found)
```

<!-- output -->
```text
{'River': [2047], 'FugaxML': [2047, 2079, 2111]}
```

Both report the change 47 values after it happened; FugaxML's reported
it again at its next two checks, 32 values apart. `update(value)` is
`add_element(value)`; `drift_detected` is
`detected_change()`, and `detected_warning()` exists where the detector
has a warning level.

## 4. Which class replaces which

This table is printed by the page itself, so every name in it exists in
both libraries.

```python
from river import anomaly as r_anomaly, cluster as r_cluster, dummy, ensemble, forest, linear_model, naive_bayes, neighbors
from river import preprocessing as r_pre

from fugaxml import anomaly, classifier, cluster, preprocessing, regressor
from fugaxml.drift import detectors

pairs = [
    (tree.HoeffdingTreeClassifier, classifier.HoeffdingTree), (tree.HoeffdingAdaptiveTreeClassifier, classifier.HoeffdingAdaptiveTree),
    (tree.ExtremelyFastDecisionTreeClassifier, classifier.EFDT), (tree.SGTClassifier, classifier.StochasticGradientTree),
    (naive_bayes.GaussianNB, classifier.NaiveBayes), (neighbors.KNNClassifier, classifier.KNN),
    (linear_model.LogisticRegression, classifier.SGDClassifier), (linear_model.PAClassifier, classifier.PassiveAggressiveClassifier),
    (ensemble.BaggingClassifier, classifier.OnlineBagging), (ensemble.ADWINBaggingClassifier, classifier.OnlineAdwinBagging),
    (ensemble.LeveragingBaggingClassifier, classifier.LeveragingBagging), (ensemble.AdaBoostClassifier, classifier.OzaBoost),
    (ensemble.SRPClassifier, classifier.StreamingRandomPatches), (forest.ARFClassifier, classifier.AdaptiveRandomForestClassifier),
    (dummy.NoChangeClassifier, classifier.NoChange), (dummy.PriorClassifier, classifier.MajorityClass),
    (tree.HoeffdingTreeRegressor, regressor.FIMTDD), (tree.SGTRegressor, regressor.StochasticGradientTree),
    (neighbors.KNNRegressor, regressor.KNNRegressor), (linear_model.LinearRegression, regressor.SGDRegressor),
    (linear_model.PARegressor, regressor.PassiveAggressiveRegressor), (forest.ARFRegressor, regressor.AdaptiveRandomForestRegressor),
    (dummy.StatisticRegressor, regressor.TargetMean),
    (r_anomaly.HalfSpaceTrees, anomaly.HalfSpaceTrees), (r_anomaly.LODA, anomaly.Loda),
    (r_cluster.CluStream, cluster.Clustream), (r_cluster.DenStream, cluster.Denstream_with_dbscan),
    (river_drift.ADWIN, detectors.ADWIN), (river_drift.PageHinkley, detectors.PageHinkley), (river_drift.binary.DDM, detectors.DDM),
    (river_drift.binary.EDDM, detectors.EDDM), (river_drift.binary.HDDMA, detectors.HDDMAverage), (river_drift.binary.HDDMW, detectors.HDDMWeighted),
    (r_pre.StandardScaler, preprocessing.StandardScaler), (r_pre.MinMaxScaler, preprocessing.MinMaxScaler),
    (r_pre.RobustScaler, preprocessing.RobustScaler), (r_pre.OneHotEncoder, preprocessing.OneHotEncoder),
    (r_pre.FeatureHasher, preprocessing.FeatureHasher), (r_pre.StatImputer, preprocessing.Imputer),
]
short = lambda c: "drift.binary" if ".drift.binary" in c.__module__ else c.__module__.split(".")[1]
for theirs, ours in pairs:
    print(f"{short(theirs) + '.' + theirs.__name__:44s} {ours.__module__.replace('fugaxml.', '') + '.' + ours.__name__}")
```

<!-- output -->
```text
tree.HoeffdingTreeClassifier                 classifier.HoeffdingTree
tree.HoeffdingAdaptiveTreeClassifier         classifier.HoeffdingAdaptiveTree
tree.ExtremelyFastDecisionTreeClassifier     classifier.EFDT
tree.SGTClassifier                           classifier.StochasticGradientTree
naive_bayes.GaussianNB                       classifier.NaiveBayes
neighbors.KNNClassifier                      classifier.KNN
linear_model.LogisticRegression              classifier.SGDClassifier
linear_model.PAClassifier                    classifier.PassiveAggressiveClassifier
ensemble.BaggingClassifier                   classifier.OnlineBagging
ensemble.ADWINBaggingClassifier              classifier.OnlineAdwinBagging
ensemble.LeveragingBaggingClassifier         classifier.LeveragingBagging
ensemble.AdaBoostClassifier                  classifier.OzaBoost
ensemble.SRPClassifier                       classifier.StreamingRandomPatches
forest.ARFClassifier                         classifier.AdaptiveRandomForestClassifier
dummy.NoChangeClassifier                     classifier.NoChange
dummy.PriorClassifier                        classifier.MajorityClass
tree.HoeffdingTreeRegressor                  regressor.FIMTDD
tree.SGTRegressor                            regressor.StochasticGradientTree
neighbors.KNNRegressor                       regressor.KNNRegressor
linear_model.LinearRegression                regressor.SGDRegressor
linear_model.PARegressor                     regressor.PassiveAggressiveRegressor
forest.ARFRegressor                          regressor.AdaptiveRandomForestRegressor
dummy.StatisticRegressor                     regressor.TargetMean
anomaly.HalfSpaceTrees                       anomaly.HalfSpaceTrees
anomaly.LODA                                 anomaly.Loda
cluster.CluStream                            cluster.Clustream
cluster.DenStream                            cluster.Denstream_with_dbscan
drift.ADWIN                                  drift.detectors.ADWIN
drift.PageHinkley                            drift.detectors.PageHinkley
drift.binary.DDM                             drift.detectors.DDM
drift.binary.EDDM                            drift.detectors.EDDM
drift.binary.HDDMA                           drift.detectors.HDDMAverage
drift.binary.HDDMW                           drift.detectors.HDDMWeighted
preprocessing.StandardScaler                 preprocessing.StandardScaler
preprocessing.MinMaxScaler                   preprocessing.MinMaxScaler
preprocessing.RobustScaler                   preprocessing.RobustScaler
preprocessing.OneHotEncoder                  preprocessing.OneHotEncoder
preprocessing.FeatureHasher                  preprocessing.FeatureHasher
preprocessing.StatImputer                    preprocessing.Imputer
```

A pair is the same method, not the same numbers: defaults differ (grace
period, split test, number of trees), and River's `HoeffdingTreeRegressor`
and FugaxML's `FIMTDD` are two members of one family. Compare on your own
data before you switch, as in step 1.

FugaxML has no equivalent of River's `AMFClassifier`, `LASTClassifier`,
`KSWIN`, `OneClassSVM`, `LocalOutlierFactor`, `DBSTREAM`, the
recommender and time-series modules, or the text features. For those,
keep the River model.

## 5. Keep the River model while you move

You do not have to change everything at once.
[`fugaxml.adapters`](adapters.md) wraps a River model so that it runs in
FugaxML's streams, pipelines and evaluation:

```python
from fugaxml.adapters import RiverClassifier

stream = NumpyStream(X, y, feature_names=names)
kept = prequential_evaluation(stream, RiverClassifier(schema, tree.HoeffdingTreeClassifier()))
print(f"River's tree inside FugaxML's evaluation: {kept.cumulative.accuracy():.1f} %")
```

<!-- output -->
```text
River's tree inside FugaxML's evaluation: 81.1 %
```

Then replace the model with its pair from the table when the numbers on
your data say it does the job.
