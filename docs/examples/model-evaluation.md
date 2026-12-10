# Evaluating models

On a stream there is no separate test set: each instance is first predicted
and then learned (test-then-train, or prequential evaluation). Every
prediction is made on unseen data, and all the data is used.

```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream.generator import RandomRBFGeneratorDrift

stream = RandomRBFGeneratorDrift(number_of_classes=3, number_of_drifting_centroids=10, magnitude_of_change=0.001)
schema = stream.get_schema()

results = prequential_evaluation(stream, HoeffdingTree(schema), max_instances=20_000, window_size=4_000)
```

## Two views of the same run

`cumulative` is over everything seen; `windowed` is one row per window, so
you can see whether the model gets better or worse:

```python
print(f"overall accuracy {results.cumulative.accuracy():.1f} %")
print(results.windowed.metrics_per_window()[["instances", "accuracy", "kappa", "kappa_t"]].round(1))
```

<!-- output -->
```text
overall accuracy 69.2 %
   instances  accuracy  kappa  kappa_t
0     4000.0      58.0   32.8     34.8
1     8000.0      75.0   60.4     61.2
2    12000.0      73.4   58.7     59.0
3    16000.0      71.2   54.5     54.6
4    20000.0      68.5   50.4     50.5
```

## Which metric

| Metric | Reads as | Use it when |
|---|---|---|
| `accuracy()` | percent of correct predictions | classes are balanced |
| `kappa()` | accuracy above guessing by class frequency | classes are unbalanced |
| `kappa_t()` | accuracy above repeating the previous label | labels come in runs (time dependence) |
| `kappa_m()` | accuracy above always saying the majority class | one class dominates |
| `f1_score()`, `precision()`, `recall()` | averaged over classes | every class matters equally |

A `kappa_t` at or below 0 means that the model is no better than repeating
the last label it saw, however high its accuracy.

```python
metrics = results.cumulative
print(f"accuracy {metrics.accuracy():.1f}  kappa {metrics.kappa():.1f}  kappa_t {metrics.kappa_t():.1f}  kappa_m {metrics.kappa_m():.1f}  F1 {metrics.f1_score():.1f}")
```

<!-- output -->
```text
accuracy 69.2  kappa 51.4  kappa_t 52.0  kappa_m 45.2  F1 69.2
```

## Several models on the same instances

```python
from fugaxml.classifier import AdaptiveRandomForestClassifier, NaiveBayes
from fugaxml.evaluation import prequential_evaluation_multiple_learners

models = {
    "Naive Bayes": NaiveBayes(schema),
    "Hoeffding Tree": HoeffdingTree(schema),
    "Adaptive Random Forest": AdaptiveRandomForestClassifier(schema, ensemble_size=10),
}
all_results = prequential_evaluation_multiple_learners(stream, models, max_instances=20_000, window_size=4_000)
for name, r in all_results.items():
    print(f"{name:<24} {r.cumulative.accuracy():5.1f} %   {r.wallclock():.2f} s")
```

<!-- output -->
```text
Naive Bayes               61.6 %   0.01 s
Hoeffding Tree            69.2 %   0.02 s
Adaptive Random Forest    87.4 %   0.25 s
```

## Keeping the predictions

```python
results = prequential_evaluation(stream, HoeffdingTree(schema), max_instances=1_000, store_predictions=True, store_y=True)
print("predicted:", results.predictions()[-10:])
print("true:     ", results.ground_truth_y()[-10:])
```

<!-- output -->
```text
predicted: [2 2 1 1 1 1 2 1 1 0]
true:      [2 1 1 1 1 2 0 2 0 2]
```

## Your own loop

When you need something the functions do not do, the evaluators can be
updated by hand, one prediction at a time:

```python
from fugaxml.evaluation import ClassificationEvaluator

stream.restart()
model, evaluator = HoeffdingTree(schema), ClassificationEvaluator(schema=schema)
for _ in range(5_000):
    instance = stream.next_instance()
    evaluator.update(instance.y_index, model.predict(instance))
    model.train(instance)
print(f"accuracy {evaluator.accuracy():.1f} % over {int(evaluator.instances_seen)} instances")
```

<!-- output -->
```text
accuracy 60.5 % over 5000 instances
```

## A plot

`plot_windowed_results` draws the windowed metric of one or more runs
(`pip install matplotlib`):

<!-- skip -->
```python
from fugaxml.evaluation.visualization import plot_windowed_results

plot_windowed_results(*all_results.values(), metric="accuracy", figure_name="accuracy")
```
