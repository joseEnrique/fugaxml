# Multiclass classification

Nothing changes in the code with more than two classes: the schema carries
the number of classes and every classifier accepts any number.

```python
from fugaxml.classifier import AdaptiveRandomForestClassifier
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream.generator import RandomRBFGenerator

stream = RandomRBFGenerator(number_of_classes=5, number_of_attributes=10)
schema = stream.get_schema()
print(schema.get_num_classes(), "classes:", schema.get_label_values())

model = AdaptiveRandomForestClassifier(schema, ensemble_size=10)
results = prequential_evaluation(stream, model, max_instances=20_000, window_size=5_000)
print(f"accuracy {results.cumulative.accuracy():.1f} %, kappa {results.cumulative.kappa():.1f}")
```

<!-- output -->
```text
5 classes: ['class1', 'class2', 'class3', 'class4', 'class5']
accuracy 87.0 %, kappa 83.1
```

## One figure per class

Overall accuracy can hide a class that is never predicted. `metrics_dict()`
has every metric, with precision, recall and F1 both averaged over the
classes and for each class (by its index):

```python
metrics = results.cumulative.metrics_dict()
print(f"macro F1 {metrics['f1_score']:.1f}")
for index, label in enumerate(schema.get_label_values()):
    print(f"{label}: precision {metrics[f'precision_{index}']:.1f}  recall {metrics[f'recall_{index}']:.1f}  F1 {metrics[f'f1_score_{index}']:.1f}")
```

<!-- output -->
```text
macro F1 87.0
class1: precision 88.6  recall 82.3  F1 85.3
class2: precision 87.2  recall 80.9  F1 83.9
class3: precision 89.5  recall 85.4  F1 87.4
class4: precision 86.5  recall 93.2  F1 89.7
class5: precision 84.8  recall 85.9  F1 85.4
```

## How the model does over time

`results.windowed` holds the same metrics for each window of `window_size`
instances, as a pandas table (`pip install pandas`):

```python
print(results.windowed.metrics_per_window()[["instances", "accuracy", "kappa", "f1_score"]].round(1))
```

<!-- output -->
```text
   instances  accuracy  kappa  f1_score
0     5000.0      79.0   72.6      79.0
1    10000.0      89.0   85.7      89.0
2    15000.0      89.5   86.5      89.5
3    20000.0      90.4   87.5      90.4
```

## Probabilities

```python
instance = stream.next_instance()
probabilities = model.predict_proba(instance)
print("probabilities:", probabilities.round(2))
print("predicted:", model.predict(instance), " true:", instance.y_index)
```

<!-- output -->
```text
probabilities: [0.04 0.16 0.06 0.22 0.52]
predicted: 4  true: 0
```
