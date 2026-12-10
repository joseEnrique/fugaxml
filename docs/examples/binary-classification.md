# Binary classification

The task: predict one of two classes for each instance of a stream, and
learn from its label right after.

## A stream

`SEA` is a synthetic stream with three numeric attributes and two classes.
It needs no file:

```python
from fugaxml.stream.generator import SEA

stream = SEA()
instance = stream.next_instance()
print(instance.x)          # the attributes
print(instance.y_index)    # the class, as an index
print(instance.y_label)    # the class, as its name
```

<!-- output -->
```text
[8.11612159 7.47104716 1.00150904]
1
groupB
```

The schema says what the instances look like. Every model is created from
it:

```python
schema = stream.get_schema()
print(schema.get_num_attributes(), "attributes,", schema.get_num_classes(), "classes:", schema.get_label_values())
```

<!-- output -->
```text
3 attributes, 2 classes: ['groupA', 'groupB']
```

## Test, then train

A model has two methods: `predict` and `train`. On a stream you call them in
that order for every instance, so each prediction is made on data the model
has not seen:

```python
from fugaxml.classifier import HoeffdingTree

stream.restart()
model = HoeffdingTree(schema)

correct = 0
for n in range(1, 10_001):
    instance = stream.next_instance()
    correct += model.predict(instance) == instance.y_index
    model.train(instance)
    if n in (100, 1_000, 10_000):
        print(f"after {n:>6} instances: {correct / n:.1%} correct")
```

<!-- output -->
```text
after    100 instances: 81.0% correct
after   1000 instances: 86.2% correct
after  10000 instances: 86.4% correct
```

`predict_proba` gives the probability of each class instead of the most
likely one:

```python
print(model.predict_proba(instance))
```

<!-- output -->
```text
[0.13171643 0.86828357]
```

## The same loop in one call

`prequential_evaluation` runs that loop (in Rust, so much faster) and
collects the metrics:

```python
from fugaxml.evaluation import prequential_evaluation

results = prequential_evaluation(stream, HoeffdingTree(schema), max_instances=10_000)
print(f"accuracy {results.cumulative.accuracy():.1f} %")
print(f"kappa    {results.cumulative.kappa():.1f}")
print(f"seconds  {results.wallclock():.3f}")
```

<!-- output -->
```text
accuracy 86.4 %
kappa    69.3
seconds  0.002
```

Accuracy and kappa are percentages. Kappa is 0 for a model that only guesses
by the class frequencies and 100 for a perfect one, so it is the figure to
read when one class is much more common than the other.

## Comparing models

```python
from fugaxml.classifier import AdaptiveRandomForestClassifier, NaiveBayes
from fugaxml.evaluation import prequential_evaluation_multiple_learners

models = {
    "Naive Bayes": NaiveBayes(schema),
    "Hoeffding Tree": HoeffdingTree(schema),
    "Adaptive Random Forest": AdaptiveRandomForestClassifier(schema, ensemble_size=10),
}
for name, result in prequential_evaluation_multiple_learners(stream, models, max_instances=10_000).items():
    print(f"{name:<24} accuracy {result.cumulative.accuracy():.1f} %   kappa {result.cumulative.kappa():.1f}")
```

<!-- output -->
```text
Naive Bayes              accuracy 87.8 %   kappa 72.3
Hoeffding Tree           accuracy 86.4 %   kappa 69.3
Adaptive Random Forest   accuracy 88.1 %   kappa 73.2
```

`SEA` flips 10 % of its labels at random, so no model can pass 90 %.

Next: [more than two classes](multiclass-classification.md), or a stream
that [changes over time](concept-drift.md).
