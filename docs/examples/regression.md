# Regression

The target is a number. Instances have `y_value` instead of `y_index`, and
the models are in `fugaxml.regressor`.

```python
from fugaxml.stream.generator import HyperPlaneRegression

stream = HyperPlaneRegression()
schema = stream.get_schema()
instance = stream.next_instance()
print(schema.is_regression(), schema.get_num_attributes(), "attributes")
print(f"target: {instance.y_value:.2f}")
```

<!-- output -->
```text
True 10 attributes
target: 238.46
```

## Test, then train

```python
from fugaxml.regressor import FIMTDD

stream.restart()
model = FIMTDD(schema)

absolute_error = 0.0
for n in range(1, 10_001):
    instance = stream.next_instance()
    absolute_error += abs(model.predict(instance) - instance.y_value)
    model.train(instance)
print(f"mean absolute error over 10,000 instances: {absolute_error / n:.2f}")
```

<!-- output -->
```text
mean absolute error over 10,000 instances: 18.40
```

## Comparing regressors

`prequential_evaluation` takes regressors too, and reports the mean absolute
error, the root mean squared error and R²:

```python
from fugaxml.evaluation import prequential_evaluation
from fugaxml.regressor import AdaptiveRandomForestRegressor, KNNRegressor, TargetMean

models = {
    "Target mean (baseline)": TargetMean(schema),
    "k nearest neighbours": KNNRegressor(schema, k=5),
    "FIMT-DD tree": FIMTDD(schema),
    "Adaptive Random Forest": AdaptiveRandomForestRegressor(schema, ensemble_size=10),
}
for name, model in models.items():
    metrics = prequential_evaluation(stream, model, max_instances=10_000).cumulative
    print(f"{name:<24} MAE {metrics.mae():7.2f}   RMSE {metrics.rmse():7.2f}   R2 {metrics.r2():5.2f}")
```

<!-- output -->
```text
Target mean (baseline)   MAE   44.40   RMSE   55.41   R2  0.00
k nearest neighbours     MAE   18.66   RMSE   25.10   R2  0.79
FIMT-DD tree             MAE   18.40   RMSE   32.27   R2  0.66
Adaptive Random Forest   MAE   20.42   RMSE   27.43   R2  0.75
```

`TargetMean` always predicts the mean seen so far. A model that does not
beat it has learned nothing; its R² is 0 by definition.

## Your own numbers

A regression stream from NumPy arrays needs `target_type="numeric"`:

```python
import numpy as np

from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
X = rng.uniform(0, 10, size=(5_000, 3))
y = 2.0 * X[:, 0] - X[:, 1] + rng.normal(0, 0.5, 5_000)

stream = NumpyStream(X, y, target_type="numeric")
metrics = prequential_evaluation(stream, FIMTDD(stream.get_schema())).cumulative
print(f"MAE {metrics.mae():.2f}, R2 {metrics.r2():.2f}")
```

<!-- output -->
```text
MAE 1.06, R2 0.94
```
