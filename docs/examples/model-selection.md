# Choosing a model automatically

Which model is best depends on the stream, and can change while it runs. The
selectors in `fugaxml.automl` train several candidates at once and predict
with the best ones.

## The candidates on their own

```python
from fugaxml.classifier import HoeffdingAdaptiveTree, HoeffdingTree, KNN, NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream.drift import AbruptDrift, DriftStream
from fugaxml.stream.generator import SineGenerator

# Two very different concepts, one after the other.
stream = DriftStream(stream=[
    SineGenerator(classification_function=1),
    AbruptDrift(position=10_000),
    SineGenerator(classification_function=3),
])
schema = stream.get_schema()

candidates = [NaiveBayes, HoeffdingTree, HoeffdingAdaptiveTree, KNN]
for candidate in candidates:
    r = prequential_evaluation(stream, candidate(schema), max_instances=20_000)
    print(f"{candidate.__name__:<24} {r.cumulative.accuracy():.1f} %")
```

<!-- output -->
```text
NaiveBayes               86.9 %
HoeffdingTree            92.0 %
HoeffdingAdaptiveTree    92.7 %
KNN                      91.9 %
```

## A selector over them

`AdaptiveModelSelectionClassifier` trains every candidate, keeps track of
how each has done recently, and predicts with the best (or a vote of the
best few). It also watches for drift and then looks at recent performance
only:

```python
from fugaxml.automl import AdaptiveModelSelectionClassifier

selector = AdaptiveModelSelectionClassifier(schema, base_classifiers=candidates)
r = prequential_evaluation(stream, selector, max_instances=20_000, window_size=5_000)
print(f"selector: {r.cumulative.accuracy():.1f} %   {r.wallclock():.2f} s")
print(r.windowed.metrics_per_window()[["instances", "accuracy"]].round(1))
```

<!-- output -->
```text
selector: 95.0 %   0.40 s
   instances  accuracy
0     5000.0      96.3
1    10000.0      98.2
2    15000.0      90.5
3    20000.0      95.2
```

The selector costs about the sum of its candidates, and should be close to
the best of them without your knowing in advance which one that is.

## Trying fewer candidates

`BanditClassifier` trains one candidate per instance, chosen by how well
each has done, so it costs about one model instead of all of them. On this
stream it is much faster and less accurate than the selector above:

```python
from fugaxml.automl import BanditClassifier

bandit = BanditClassifier(schema, base_classifiers=candidates)
r = prequential_evaluation(stream, bandit, max_instances=20_000)
print(f"bandit: {r.cumulative.accuracy():.1f} %   {r.wallclock():.2f} s")
```

<!-- output -->
```text
bandit: 86.8 %   0.01 s
```

## Regression

The same selectors exist for regressors:

```python
from fugaxml.automl import AdaptiveModelSelectionRegressor
from fugaxml.regressor import FIMTDD, KNNRegressor, TargetMean
from fugaxml.stream.generator import HyperPlaneRegression

stream = HyperPlaneRegression()
schema = stream.get_schema()
selector = AdaptiveModelSelectionRegressor(schema, base_regressors=[TargetMean, KNNRegressor, FIMTDD])
r = prequential_evaluation(stream, selector, max_instances=10_000)
print(f"selector: MAE {r.cumulative.mae():.2f}")
for candidate in (TargetMean, KNNRegressor, FIMTDD):
    r = prequential_evaluation(stream, candidate(schema), max_instances=10_000)
    print(f"{candidate.__name__:<14} MAE {r.cumulative.mae():.2f}")
```

<!-- output -->
```text
selector: MAE 13.66
TargetMean     MAE 44.40
KNNRegressor   MAE 20.27
FIMTDD         MAE 18.40
```
