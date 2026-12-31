# Coming from CapyMOA

FugaxML's stream API has the module names, class names and parameters of
[CapyMOA](https://capymoa.org): for most programs, moving is changing the
word `capymoa` to `fugaxml` in the imports. What changes underneath is
that there is no Java: the learners are in the Rust core, so nothing has
to be installed besides the wheel and there is no JVM to start.

## 1. Change the imports

This program is written for CapyMOA. With `fugaxml` in its five imports
and no other change, it runs:

```python
from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingAdaptiveTree, HoeffdingTree
from fugaxml.drift.detectors import ADWIN
from fugaxml.evaluation import ClassificationEvaluator, prequential_evaluation
from fugaxml.stream.drift import AbruptDrift, DriftStream
from fugaxml.stream.generator import SEA

stream = SEA(function=1)
schema = stream.get_schema()
results = prequential_evaluation(stream=stream, learner=HoeffdingTree(schema=schema), max_instances=20000, window_size=5000)
print("HoeffdingTree          %.2f" % results.cumulative.accuracy(), list(results.windowed.metrics_per_window()["accuracy"].round(2)))

stream = SEA(function=1)
model, evaluator, detector = HoeffdingAdaptiveTree(schema=schema), ClassificationEvaluator(schema=schema), ADWIN()
seen = 0
while stream.has_more_instances() and seen < 10000:
    instance = stream.next_instance()
    prediction = model.predict(instance)
    evaluator.update(instance.y_index, prediction)
    detector.add_element(float(prediction == instance.y_index))
    model.train(instance)
    seen += 1
print("HoeffdingAdaptiveTree  %.2f" % evaluator.accuracy())

drifting = DriftStream(stream=[SEA(function=1), AbruptDrift(position=5000), SEA(function=3)])
forest = AdaptiveRandomForestClassifier(schema=drifting.get_schema(), ensemble_size=10)
results = prequential_evaluation(stream=drifting, learner=forest, max_instances=10000)
print("AdaptiveRandomForest   %.2f" % results.cumulative.accuracy())
```

<!-- output -->
```text
HoeffdingTree          87.14 [85.44, 87.28, 88.12, 87.72]
HoeffdingAdaptiveTree  85.98
AdaptiveRandomForest   86.96
```

The same lines with `capymoa` in the imports, run with CapyMOA 0.15.1,
print 87.22 with windows 85.54, 87.08, 88.0, 88.24; then 86.30 and 87.37.
The numbers are close and not equal: the two libraries are separate
implementations of the same algorithms. On the same file
(`benchmarks/data/mixed.arff`, 20,000 instances, default parameters),
NaiveBayes gave 77.98 in both; HoeffdingTree 88.49 in CapyMOA and 90.32 in
FugaxML, HoeffdingAdaptiveTree 88.79 and 88.70, KNN 75.00 and 75.69,
AdaptiveRandomForestClassifier 91.38 and 91.77. So check the results on
your own data when you switch; the [reports](../reports/README.md) hold
the comparisons made for each family.

## 2. What is there and what is not

Names of CapyMOA 0.15.1 that FugaxML 1.0 has in the module of the same
name (counted by importing both):

| Module | CapyMOA names | In FugaxML | Not in FugaxML |
|---|---|---|---|
| `classifier` | 27 | 22 | `LAST`, `PLASTIC`, `DynamicEnsembleMemberSelection`, `Finetune`, `ShrubsClassifier` |
| `regressor` | 15 | 15 | |
| `anomaly` | 10 | 9 | `Autoencoder` |
| `drift.detectors` | 30 | 29 | `ABCD` |
| `evaluation` | 12 | 9 | `PredictionIntervalEvaluator`, `PredictionIntervalWindowedEvaluator`, `prequential_ssl_evaluation` |
| `automl` | 4 | 4 | |
| `stream` | 6 | 6 | (besides `MOAStream` and `TorchStream`) |
| `stream.generator` | 15 | 15 | (besides the `MOA_*` classes) |
| `stream.drift` | 17 | 17 | (besides `MOAStream` and `MOA_ConceptDriftStream`) |

Parts of CapyMOA with no module of the same name:

| CapyMOA | In FugaxML |
|---|---|
| `MOAStream`, `MOA_*` generators, building a learner from a MOA command line | nothing: there is no MOA underneath. The generators are native classes with the same parameters |
| `capymoa.stream.preprocessing` | [`fugaxml.preprocessing`](feature-engineering.md): transforms and pipelines of its own design |
| `capymoa.datasets` | no downloader: read your file with `stream_from_file` |
| `capymoa.ocl`, `Finetune`, `TorchStream` | [`fugaxml.deep.TorchLearner`](deep-learning.md) wraps a PyTorch module; the continual-learning strategies of `ocl` are not there |
| prediction-interval evaluators | `AdaptiveInterval` gives the intervals ([probabilities and intervals](probabilities-and-intervals.md)); their evaluators are not there |

## 3. What you gain that CapyMOA's API does not have

The same names keep working; these are additions:

- [labels that arrive late](../evaluation-protocols.md), with sessions
  that can be checkpointed and restored;
- [pipelines](pipelines.md) of transforms and a learner as one model;
- [anomaly scores turned into alerts](anomaly-alerts.md);
- [streams over pandas, Polars, Arrow and Parquet](data-sources.md);
- [saving and loading](saving-loading.md) any learner with `save`,
  `load` or `pickle`;
- the array API of the top-level module, which runs a whole evaluation
  in one call on NumPy arrays ([NumPy arrays](numpy-arrays.md)).

## 4. Keep a CapyMOA learner while you move

A CapyMOA learner already has `train` and `predict` on instances, but its
instances are Java objects, so it cannot be dropped into FugaxML's
evaluation. Move the data and the evaluation first by running both
libraries on the same file, as in step 1, and switch each learner when
its numbers agree with what you need.
