# `fugaxml.classifier`

Classifiers with CapyMOA's constructors and methods.

## `AdaptiveRandomForestClassifier`

```python
AdaptiveRandomForestClassifier(schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, base_learner: Classifier | None = None, ensemble_size: int = 100, max_features: float | int | str | None = 0.6, lambda_param: float = 6.0, minibatch_size: int | None = None, number_of_jobs: int | None = 1, drift_detection_method=None, warning_detection_method=None, disable_weighted_vote: bool = False, disable_drift_detection: bool = False, disable_background_learner: bool = False, nb_zero_fallback: bool = False, missing_split: str = 'weighted')
```

Adaptive Random Forest with CapyMOA's signature.

`max_features`: float in [0, 1] = fraction of the features, int = exact
number, "sqrt" = sqrt(M) + 1, None = 60 %.
Detector arguments accept `fugaxml.drift.detectors.ADWIN` instances.
`nb_zero_fallback` (False: a leaf without usable Naive Bayes information
abstains) and `missing_split` are fugaxml-specific options (see
docs/DECISIONS.md and `HoeffdingTree`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `CSMOTE`

```python
CSMOTE(schema: Schema | None = None, random_seed: int = 0, base_learner: Classifier | None = None, neighbors: int = 10, threshold: float = 0.5, min_size_allowed: int = 100, disable_drift_detection: bool = False)
```

Continuous SMOTE for imbalanced binary streams (`capymoa.classifier.CSMOTE`).

`base_learner` is a fugaxml HoeffdingTree (default: a tree with MOA's
defaults, as CapyMOA's ``"trees.HoeffdingTree"``) or NaiveBayes; MOA CLI
strings are not supported.

The drift detector resets the base learner when its error grows. In MOA
the check is inverted (the learner is reset when its accuracy improves
and never when it degrades).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `Classifier`

```python
Classifier(schema: Schema | None, random_seed: int = 1)
```

Base class: `train(instance)`, `predict(instance)`, `predict_proba(instance)`.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `DynamicWeightedMajority`

```python
DynamicWeightedMajority(schema: Schema | None = None, random_seed: int = 1, base_learner: Classifier | None = None, period: int = 50, beta: float = 0.5, theta: float = 0.01, max_experts: int = 10000)
```

Dynamic Weighted Majority (`capymoa.classifier.DynamicWeightedMajority`).
`base_learner` is a fugaxml NaiveBayes (default, as in MOA) or HoeffdingTree.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `EFDT`

```python
EFDT(schema: Schema | None = None, random_seed: int = 0, grace_period: int = 200, min_samples_reevaluate: int = 200, split_criterion: str = 'InfoGainSplitCriterion', confidence: float = 0.001, tie_threshold: float = 0.05, leaf_prediction: int | str = 'NaiveBayesAdaptive', nb_threshold: int = 0, numeric_attribute_observer: str = 'GaussianNumericAttributeClassObserver', binary_split: bool = False, max_byte_size: float = 33554433, memory_estimate_period: int = 1000000, stop_mem_management: bool = True, remove_poor_attrs: bool = False, disable_prepruning: bool = True, nb_zero_fallback: bool = True)
```

Extremely Fast Decision Tree (`capymoa.classifier.EFDT`).

Memory management (`max_byte_size`, `stop_mem_management`) and
`remove_poor_attrs` are not implemented; pre-pruning is always disabled
(CapyMOA's default).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `HoeffdingAdaptiveTree`

```python
HoeffdingAdaptiveTree(schema: Schema | None = None, random_seed: int = 0, grace_period: int = 200, split_criterion: str = 'InfoGainSplitCriterion', confidence: float = 0.001, tie_threshold: float = 0.05, leaf_prediction: int | str = 'NaiveBayesAdaptive', nb_threshold: int = 0, numeric_attribute_observer: str = 'GaussianNumericAttributeClassObserver', binary_split: bool = False, max_byte_size: float = 33554433, memory_estimate_period: int = 1000000, stop_mem_management: bool = True, remove_poor_attrs: bool = False, disable_prepruning: bool = True, nb_zero_fallback: bool = True)
```

Hoeffding Adaptive Tree (`capymoa.classifier.HoeffdingAdaptiveTree`).

Memory management and `remove_poor_attrs` are not implemented. Leaves
train with Poisson(1) weights, so results depend on `random_seed`.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `HoeffdingTree`

```python
HoeffdingTree(schema: Schema | None = None, random_seed: int = 0, grace_period: int = 200, split_criterion: str = 'InfoGainSplitCriterion', confidence: float = 0.001, tie_threshold: float = 0.05, leaf_prediction: int | str = 'NaiveBayesAdaptive', nb_threshold: int = 0, numeric_attribute_observer: str = 'GaussianNumericAttributeClassObserver', binary_split: bool = False, max_byte_size: float = 33554433, memory_estimate_period: int = 1000000, stop_mem_management: bool = True, remove_poor_attrs: bool = False, disable_prepruning: bool = True, nb_zero_fallback: bool = True, missing_split: str = 'weighted')
```

Hoeffding Tree with `capymoa.classifier.HoeffdingTree`'s signature.

Two parameters are specific to fugaxml (see docs/DECISIONS.md):

* `nb_zero_fallback`: set it to False to reproduce MOA's behaviour when
  every class has zero likelihood in a Naive Bayes leaf.
* `missing_split`: what happens when the feature tested by a split node is
  missing. "weighted" (default) averages the predictions of all branches
  and trains the heaviest one, "most_common" follows the heaviest branch,
  "stop" is MOA (predict with the split node's class counts, do not train).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `KNN`

```python
KNN(schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, k: int = 3, window_size: int = 1000)
```

k-nearest neighbours over a sliding window (`capymoa.classifier.KNN`).

Numeric features are scaled by their range in the window. On numeric
data the predictions match CapyMOA's almost exactly; with nominal
features or missing values they can differ (see docs/DECISIONS.md).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `LeveragingBagging`

```python
LeveragingBagging(schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, base_learner: Classifier | None = None, ensemble_size: int = 100, minibatch_size: int | None = None, number_of_jobs: int | None = None)
```

Leveraging Bagging (`capymoa.classifier.LeveragingBagging`):
Poisson(6) weights plus ADWIN, without output codes.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `MajorityClass`

```python
MajorityClass(schema: Schema | None = None)
```

Predicts the most frequent class seen so far (`capymoa.classifier.MajorityClass`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `NaiveBayes`

```python
NaiveBayes(schema: Schema | None = None, random_seed: int = 0)
```

Base class: `train(instance)`, `predict(instance)`, `predict_proba(instance)`.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `NoChange`

```python
NoChange(schema: Schema | None = None)
```

Predicts the label of the previous instance (`capymoa.classifier.NoChange`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `OnlineAdwinBagging`

```python
OnlineAdwinBagging(schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, base_learner: Classifier | None = None, ensemble_size: int = 100, minibatch_size: int | None = None, number_of_jobs: int | None = None)
```

Online bagging with ADWIN (`capymoa.classifier.OnlineAdwinBagging`):
Poisson(1) weights; when a member's error grows, the worst member is reset.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `OnlineBagging`

```python
OnlineBagging(schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, base_learner: Classifier | None = None, ensemble_size: int = 100, minibatch_size: int | None = None, number_of_jobs: int | None = None)
```

Online Bagging (OzaBag) with `capymoa.classifier.OnlineBagging`'s signature.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `OnlineSmoothBoost`

```python
OnlineSmoothBoost(schema: Schema | None = None, random_seed: int = 0, base_learner: Classifier | None = None, boosting_iterations: int = 100, gamma: float = 0.1)
```

Online Smooth Boost (`capymoa.classifier.OnlineSmoothBoost`).
`base_learner` is a fugaxml HoeffdingTree (default) or NaiveBayes.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `OzaBoost`

```python
OzaBoost(schema: Schema | None = None, random_seed: int = 0, base_learner: Classifier | None = None, boosting_iterations: int = 10, use_pure_boost: bool = False)
```

Online boosting (`capymoa.classifier.OzaBoost`). `base_learner` is a
fugaxml HoeffdingTree (default) or NaiveBayes.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `PassiveAggressiveClassifier`

```python
PassiveAggressiveClassifier(schema: Schema | None = None, max_step_size: float = 1.0, fit_intercept: bool = True, loss: str = 'hinge', n_jobs: int | None = None, class_weight=None, average: bool = False, random_seed: int = 1)
```

Passive-Aggressive classifier (`capymoa.classifier.PassiveAggressiveClassifier`):
`loss="hinge"` is PA-I, `"squared_hinge"` is PA-II; `max_step_size` is C.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `SAMkNN`

```python
SAMkNN(schema: Schema | None = None, random_seed: int = 1, k: int = 5, limit: int = 5000, min_stm_size: int = 50, relative_ltm_size: float = 0.4, recalculate_stm_error: bool = False)
```

Self-adjusting memory kNN (`capymoa.classifier.SAMkNN`; Losing et al., 2016).

`random_seed` seeds the k-means++ initialisation of the LTM compression,
so runs are reproducible (MOA uses an unseeded generator there).

Differences with MOA:

* `recalculate_stm_error=True` evaluates every candidate STM size from
  scratch, as documented. In MOA the flag *disables* the exact check that
  the default mode performs.
* nominal features contribute 0/1 to the squared distance (MOA uses the
  number of the category as if it were a quantity).

A missing value is ignored in the distance (MOA yields NaN distances).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `SGDClassifier`

```python
SGDClassifier(schema: Schema | None = None, loss: str = 'hinge', penalty: str | None = 'l2', alpha: float = 0.0001, l1_ratio: float = 0.15, fit_intercept: bool = True, epsilon: float = 0.1, n_jobs: int | None = None, learning_rate: str = 'optimal', eta0: float = 0.01, random_seed: int | None = None)
```

Linear classifier trained by SGD (`capymoa.classifier.SGDClassifier`,
i.e. scikit-learn's `SGDClassifier.partial_fit` one instance at a time).

Implemented: the classification losses (`hinge`, `log_loss`,
`modified_huber`, `squared_hinge`, `perceptron`), `penalty` "l2" or None,
and the `optimal`, `constant` and `invscaling` learning rates.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `StochasticGradientTree`

```python
StochasticGradientTree(schema: Schema | None = None, grace_period: int = 200, lambda_: float = 0.1, warm_start: int = 1000, confidence: float = 1e-06, split_test: str = 'TTest', disable_resplits: bool = False)
```

Stochastic Gradient Tree (`capymoa.classifier.StochasticGradientTree`;
Gouk, Pfahringer & Frank, ACML 2019): a decision tree grown from the
gradients and Hessians of the logistic (two classes) or softmax loss.

Follows the paper, not MOA's implementation, whose defects it does not
reproduce (one discretiser shared by all attributes, a wrong pooled
variance; see `docs/DECISIONS.md`). Deterministic.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `StreamingGradientBoostedTrees`

```python
StreamingGradientBoostedTrees(schema: Schema | None = None, random_seed: int = 0, base_learner='trees.FIMTDD -s VarianceReductionSplitCriterion -g 25 -c 0.05 -e -p', boosting_iterations: int = 100, percentage_of_features: int = 75, learning_rate=0.0125, disable_one_hot: bool = False, multiply_hessian_by: int = 1, skip_training: int = 1, use_squared_loss: bool = False)
```

Streaming Gradient Boosted Trees (`capymoa.classifier.StreamingGradientBoostedTrees`;
Gunasekara et al., Machine Learning 2024): gradient boosting of streaming
regression trees with the logistic loss, one chain per class.

`base_learner` is a MOA command line as in CapyMOA; supported:
`trees.FIMTDD ...`, `meta.OzaBag -s N -l (trees.FIMTDD ...)` and
`trees.StochasticGradientTree ...`. `use_squared_loss` is not
implemented. Randomised (`random_seed`).

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `StreamingRandomPatches`

```python
StreamingRandomPatches(schema: Schema | None = None, random_seed: int = 0, base_learner: Classifier | None = None, ensemble_size: int = 100, max_features: float | int | str | None = 0.6, training_method: str = 'RandomPatches', lambda_param: float = 6.0, minibatch_size: int | None = None, number_of_jobs: int | None = None, drift_detection_method=None, warning_detection_method=None, disable_weighted_vote: bool = False, disable_drift_detection: bool = False, disable_background_learner: bool = False)
```

Streaming Random Patches (`capymoa.classifier.StreamingRandomPatches`).

Each tree learns from its own random subset of the features (60 % by
default) with Poisson(6) weights, and is replaced by a background tree,
with a new subset, when ADWIN detects a drift in its error (delta 1e-5,
warning 1e-4). Only `training_method="RandomPatches"` is implemented.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `WeightedkNN`

```python
WeightedkNN(schema: Schema | None = None, k: int = 10, limit: int = 1000)
```

Weighted k-nearest neighbours of Bahri (`capymoa.classifier.WeightedkNN`).

Not `KNN` with distance weights: the distance is the plain Euclidean one
(no scaling of the features) and each of the `k` nearest instances votes
with its *age* weight, from 1 (oldest instance of the window) to 2
(newest). Predictions are identical to CapyMOA's.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `load`

```python
load(path) -> Classifier
```

Load a learner written by `Classifier.save`. Uses pickle: only load
files you trust.
