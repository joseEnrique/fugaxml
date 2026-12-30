# `fugaxml.regressor`

Regressors with CapyMOA's constructors and methods.

## `ARFFIMTDD`

```python
ARFFIMTDD(schema: Schema | None = None, subspace_size_size: int = 2, split_criterion: str = 'VarianceReductionSplitCriterion', grace_period: int = 200, split_confidence: float = 1e-07, tie_threshold: float = 0.05, page_hinckley_alpha: float = 0.005, page_hinckley_threshold: int = 50, alternate_tree_fading_factor: float = 0.995, alternate_tree_t_min: int = 150, alternate_tree_time: int = 1500, learning_ratio: float = 0.02, learning_ratio_decay_factor: float = 0.001, learning_ratio_const: bool = False, random_seed: int | None = None)
```

Base tree of the Adaptive Random Forest for regression
(`capymoa.regressor.ARFFIMTDD`): a FIMT-DD regression tree (leaves
predict their mean target) in which each leaf observes its own random
`subspace_size_size` attributes.

As in MOA, the `learning_ratio*` arguments have no effect (this tree has
no perceptrons); they exist for signature compatibility.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `AdaptiveInterval`

```python
AdaptiveInterval(regressor, coverage: float = 0.9, window: int = 500, gamma: float = 0.005)
```

Prediction intervals around any regressor, kept at a target coverage
while the stream changes.

    model = AdaptiveInterval(FIMTDD(schema), coverage=0.9)
    low, high = model.predict_interval(instance)
    model.train(instance)

The interval is the prediction plus and minus a quantile of the
regressor's last `window` absolute errors (conformal prediction on a
sliding window), each error measured before the regressor learned from
that instance. The quantile itself is adapted (adaptive conformal
inference, Gibbs and Candes, 2021): after a target that fell outside,
the next intervals are wider, and after one inside, slightly narrower,
by steps of `gamma`. Over a long run the fraction covered then tends to
`coverage` whatever happens to the data; `gamma=0` keeps the quantile
fixed. Until the first error is known the interval is infinite.

`predict` gives the regressor's prediction. With labels that arrive
late, `predict_with_context` and `train(instance, context=...)` (what
`DelayedLabels` uses) score the interval that was given at the time of
the prediction, not a new one. `coverage_seen` and `mean_width` are
over the intervals scored so far (infinite ones count as covered and
are left out of the width).

| Method | What it does |
|---|---|
| `predict(instance) -> float` | The prediction of the wrapped regressor, without the interval. |
| `predict_interval(instance) -> tuple[float, float]` | `(low, high)`: the regressor's prediction (0.0 if it gives None) minus and plus the current half width. Infinite until the first error is known. |
| `predict_with_context(instance)` | `(prediction, context)`, where the context holds the prediction and the half width of this moment; pass it to `train(instance, context=...)` when the label arrives late. |
| `train(instance, context=None) -> None` | Score the interval against the target of `instance` (the interval of `context` if given, otherwise the current one), adapt the width with the error, then train the regressor on the instance. |

## `AdaptiveRandomForestRegressor`

```python
AdaptiveRandomForestRegressor(schema: Schema | None = None, random_seed: int = 1, tree_learner=None, ensemble_size: int = 100, max_features: float | int | str | None = 0.6, lambda_param: float = 6.0, drift_detection_method=None, warning_detection_method=None, disable_drift_detection: bool = False, disable_background_learner: bool = False)
```

Adaptive Random Forest for regression
(`capymoa.regressor.AdaptiveRandomForestRegressor`): `ensemble_size`
ARFFIMTDD trees trained with Poisson(`lambda_param`) weights, each with
ADWIN warning and drift detectors and a background tree.

`tree_learner` is an `ARFFIMTDD` whose parameters are used for every
tree (default: grace period 50, split confidence 0.01); the detector
arguments accept `fugaxml.drift.detectors.ADWIN` instances.

The detectors receive the error of each tree (MOA feeds them its
predictions) and every tree has its own random state; see
`docs/DECISIONS.md`.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `FIMTDD`

```python
FIMTDD(schema: Schema | None = None, split_criterion: str = 'VarianceReductionSplitCriterion', grace_period: int = 200, split_confidence: float = 1e-07, tie_threshold: float = 0.05, page_hinckley_alpha: float = 0.005, page_hinckley_threshold: int = 50, alternate_tree_fading_factor: float = 0.995, alternate_tree_t_min: int = 150, alternate_tree_time: int = 1500, regression_tree: bool = False, learning_ratio: float = 0.02, learning_ratio_decay_factor: float = 0.001, learning_ratio_const: bool = False, random_seed: int | None = None)
```

FIMT-DD model tree (`capymoa.regressor.FIMTDD`, i.e. MOA's `FIMTDD`):
Hoeffding regression tree with perceptron leaves and Page-Hinkley based
replacement of subtrees.

Four defects of MOA's implementation are corrected (see
`docs/DECISIONS.md`). Nominal attributes are ignored, as in MOA; missing
values are handled (MOA fails on them).
Only the variance-reduction split criterion exists.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `FadingTargetMean`

```python
FadingTargetMean(schema: Schema | None = None, factor: float = 0.99)
```

Mean of the targets with older ones discounted by `factor` per
instance (`capymoa.regressor.FadingTargetMean`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `KNNRegressor`

```python
KNNRegressor(schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, k: int = 3, median: bool = False, window_size: int = 1000)
```

Mean (or median) target of the k nearest instances of a sliding
window (`capymoa.regressor.KNNRegressor`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `NoChange`

```python
NoChange(schema: Schema | None = None)
```

Predicts the previous target, 0 before any data (`capymoa.regressor.NoChange`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `ORTO`

```python
ORTO(schema: Schema | None = None, max_trees: int = 10, max_option_level: int = 10, option_decay_factor: float = 0.9, option_fading_factor: float = 0.9995, split_criterion: str = 'VarianceReductionSplitCriterion', grace_period: int = 200, split_confidence: float = 1e-07, tie_threshold: float = 0.05, page_hinckley_alpha: float = 0.005, page_hinckley_threshold: int = 50, alternate_tree_fading_factor: float = 0.995, alternate_tree_t_min: int = 150, alternate_tree_time: int = 1500, regression_tree: bool = False, learning_ratio: float = 0.02, learning_ratio_decay_factor: float = 0.001, learning_ratio_const: bool = False, random_seed: int | None = None, option_aggregation: str = 'average')
```

Option tree for regression (`capymoa.regressor.ORTO`): a FIMT-DD tree
that, when a split attempt cannot single out one attribute, keeps the
ambiguous splits side by side in an option node and averages their
predictions (`option_aggregation="best_tree"` follows the best option).

Implements the paper (Ikonomovska et al., ICML 2011), not MOA's `ORTO`,
whose output it does not reproduce: that implementation predicts 0 for
every instance that reaches an option node (see `docs/DECISIONS.md`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `PassiveAggressiveRegressor`

```python
PassiveAggressiveRegressor(schema: Schema | None = None, max_step_size: float = 1.0, fit_intercept: bool = True, loss: str = 'epsilon_insensitive', average: bool = False, random_seed: int = 1)
```

Passive-Aggressive regression (`capymoa.regressor.PassiveAggressiveRegressor`):
`loss="epsilon_insensitive"` is PA-I, `"squared_epsilon_insensitive"` PA-II.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `Regressor`

```python
Regressor(schema: Schema | None, random_seed: int = 1, **params)
```

Base class: `train(instance)` and `predict(instance)`.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `SGDRegressor`

```python
SGDRegressor(schema: Schema | None = None, loss: str = 'squared_error', penalty: str | None = 'l2', alpha: float = 0.0001, l1_ratio: float = 0.15, fit_intercept: bool = True, epsilon: float = 0.1, learning_rate: str = 'invscaling', eta0: float = 0.01, random_seed: int | None = None)
```

Linear regression by SGD (`capymoa.regressor.SGDRegressor`, i.e.
scikit-learn's `SGDRegressor.partial_fit` one instance at a time).
`penalty` must be "l2" or None.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `SOKNL`

```python
SOKNL(schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, tree_learner=None, ensemble_size: int = 100, max_features: float | int | str | None = 0.6, lambda_param: float = 6.0, drift_detection_method=None, warning_detection_method=None, disable_drift_detection: bool = False, disable_background_learner: bool = False, disable_self_optimising: bool = False, k_value: int = 10)
```

Self-Optimising k-Nearest Leaves (`capymoa.regressor.SOKNL`; Sun,
Pfahringer, Gomes & Bifet, DMKD 2022): the Adaptive Random Forest for
regression whose leaves keep the centroid of their instances; the
prediction is the mean of the `k` trees whose leaf centroid is nearest to
the instance, and `k` is the one with the lowest sum of squared errors so
far (`k_value` fixed if `disable_self_optimising`).

`tree_learner` is a `SOKNLBT` (or `ARFFIMTDD`) whose parameters are used
for every tree; the default is grace period 50 and split confidence 0.01,
as CapyMOA's signature says (CapyMOA 0.15.1 actually hands MOA the tree
without those options, so its trees use 200 and 1e-7). Differences from
MOA are listed in `docs/DECISIONS.md`.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `SOKNLBT`

```python
SOKNLBT(schema: Schema | None = None, subspace_size_size: int = 2, split_criterion: str = 'VarianceReductionSplitCriterion', grace_period: int = 200, split_confidence: float = 1e-07, tie_threshold: float = 0.05, page_hinckley_alpha: float = 0.005, page_hinckley_threshold: int = 50, alternate_tree_fading_factor: float = 0.995, alternate_tree_t_min: int = 150, alternate_tree_time: int = 1500, learning_ratio: float = 0.02, learning_ratio_decay_factor: float = 0.001, learning_ratio_const: bool = False, random_seed: int | None = None)
```

Base tree of SOKNL (`capymoa.regressor.SOKNLBT`). In CapyMOA 0.15.1 it
makes exactly the same predictions as `ARFFIMTDD` (measured on four
streams of 5000 instances: largest difference 0.0), so it is the same
tree here: a FIMT-DD regression tree whose leaves observe a random subset
of `subspace_size_size` attributes. Inside `SOKNL` its leaves also keep
centroids.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `ShrubsRegressor`

```python
ShrubsRegressor(schema: Schema | None = None, step_size='adaptive', ensemble_regularizer: str = 'hard-L0', l_ensemble_reg: float = 32, l_l2_reg: float = 0, l_tree_reg: float = 0, normalize_weights: bool = True, burnin_steps: int = 5, update_leaves: bool = False, batch_size: int = 32, sk_dt=None)
```

Shrub Ensembles for regression (`capymoa.regressor.ShrubsRegressor`;
Buschjäger, Hess & Morik, AAAI 2022), ported from CapyMOA's own Python
(BSD-3): every instance adds a CART tree fitted on a sliding window of
`batch_size` instances; the tree weights follow proximal gradient descent
on the squared error and the ensemble keeps `l_ensemble_reg` trees
(hard-L0). Deterministic for a given `sk_dt.random_state` (default
1234), which seeds the random order in which the trees visit the
attributes (it breaks ties between equally good cuts).

`sk_dt` may be None or a `sklearn.tree.DecisionTreeRegressor` whose
`max_depth`, `min_samples_split` (int) and `min_samples_leaf` (int) are
used (other options must keep their defaults). CapyMOA's defects that are
not reproduced (targets truncated to integers, ...) are listed in
`docs/DECISIONS.md`.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `StochasticGradientTree`

```python
StochasticGradientTree(schema: Schema | None = None, grace_period: int = 200, lambda_: float = 0.1, warm_start: int = 1000, confidence: float = 1e-06, split_test: str = 'TTest', disable_resplits: bool = False)
```

Stochastic Gradient Tree regressor (`capymoa.regressor.StochasticGradientTree`;
Gouk, Pfahringer & Frank, ACML 2019): a decision tree grown from the
gradients of the squared error. Follows the paper, not MOA's
implementation (see `fugaxml.classifier.StochasticGradientTree`).
Deterministic.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `StreamingGradientBoostedRegression`

```python
StreamingGradientBoostedRegression(schema: Schema | None = None, random_seed: int = 0, base_learner='meta.OzaBag -s 10 -l (trees.FIMTDD -s VarianceReductionSplitCriterion -g 50 -c 0.01 -e)', boosting_iterations: int = 10, percentage_of_features: int = 75, learning_rate=1.0, disable_one_hot: bool = False, multiply_hessian_by: int = 1, skip_training: int = 1, use_squared_loss: bool = False)
```

Streaming Gradient Boosted Regression (`capymoa.regressor.StreamingGradientBoostedRegression`;
Gunasekara et al., DMKD 2025): boosting of streaming regressors (default:
online bagging of 10 FIMT-DD regression trees) on the residuals.

`base_learner` is a MOA command line as in CapyMOA; supported:
`trees.FIMTDD ...`, `meta.OzaBag -s N -l (trees.FIMTDD ...)` and
`trees.StochasticGradientTree ...`. Unlike MOA, the prediction includes
the learning rate (MOA predicts the unscaled sum of the learners; see
`docs/DECISIONS.md`). Randomised (`random_seed`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `TargetMean`

```python
TargetMean(schema: Schema | None = None)
```

Predicts the mean of the targets seen so far (`capymoa.regressor.TargetMean`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `load`

```python
load(path) -> Regressor
```

Load a regressor written by `Regressor.save` (pickle: only load files you trust).
