# `fugaxml.automl`

Automatic machine learning (`capymoa.automl`).

## `AdaptiveModelSelectionClassifier`

```python
AdaptiveModelSelectionClassifier(schema: Schema | None = None, random_seed: int = 1, base_classifiers: list | None = None, config_file: str | None = None, window_size=(250, 500, 1000, 2000), top_m=(1, 3, 5), metric: str = 'accuracy', drift_delta: float | None = 0.002, min_window: int = 50, reset_worst: int = 0, number_of_jobs: int | None = None, verbose: bool = False)
```

Online model selection evaluating every candidate on every instance.

Parameters
----------
base_classifiers, config_file:
    the candidates, as in `SuccessiveHalvingClassifier` (classes or
    instances; copies are trained).
window_size:
    longest horizon (instances) on which the candidates are ranked; an
    int or a sequence of ints.
top_m:
    1 predicts with the best candidate; m > 1 averages the probabilities
    of the m best, weighted by their metric over the horizon; an int or a
    sequence of ints (values above the pool size are clamped).

Every (window_size, top_m) pair is a *policy*; all policies run on the
same candidate predictions and the selector predicts with the policy
whose own predictions have the best metric over the last
`max(window_size)` instances. The default (4 windows x 3 vote sizes)
therefore also chooses the window and the vote size online; pass one
int for each to get a fixed policy.
metric:
    "accuracy", "kappa", "kappa_t", "kappa_m", "f1_score", "precision"
    or "recall" (over the horizon).
drift_delta:
    confidence of the ADWIN on the selector's 0/1 error (None: no drift
    handling, plain sliding window). When it detects an increase of the
    error, the horizon is cut to the instances ADWIN kept (at least
    `min_window`).
reset_worst:
    candidates reset to an untrained state at each detected drift (the
    worst on the new horizon; never one of the `top_m` best).
number_of_jobs:
    threads (None/1 = one, -1 = all cores); results do not depend on it.

| Method | What it does |
|---|---|
| `get_model_info() -> dict[str, Any]` | State: scores over the horizon (percent, `metric`), accuracy over the whole stream per candidate, ranking, drifts handled. |
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `AdaptiveModelSelectionRegressor`

```python
AdaptiveModelSelectionRegressor(schema: Schema | None = None, random_seed: int = 1, base_regressors: list | None = None, window_size=(250, 500, 1000, 2000), top_m=(1, 3, 5), metric: str = 'rmse', drift_delta: float | None = 0.002, min_window: int = 50, reset_worst: int = 0, number_of_jobs: int | None = None)
```

Regression form of `AdaptiveModelSelectionClassifier`: every candidate
predicts and learns on every instance; a policy (window, m) predicts with
the candidate with the best `metric` over its drift-aware sliding window,
or (m > 1) the mean of the m best weighted by inverse MSE / MAE (R²: by
R² clamped at 0); the selector uses the policy with the best `metric`
over the last `max(window_size)` instances. The ADWIN watches the selector's normalised
absolute error |e| / (|e| + r), r = fading mean (0.999) of past |e|.

| Method | What it does |
|---|---|
| `get_model_info() -> dict[str, Any]` | The state of the selector as a dict: the best model (index and name), the score under `metric` and the RMSE of every model, the best five, the drifts found and the resets made, the instances seen, and the window policies with their scores and the one chosen. |
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `AutoClass`

```python
AutoClass(schema: Schema = None, random_seed: int = 0, configuration_json: str = '../../data/settings_autoclass.json', base_classifiers: list | None = None, number_active_classifiers: int = 1, weight_classifiers: bool = False)
```

AutoClass automl algorithm by Bahri and Georgantas.

An evolving ensemble of configurations of the algorithms listed in
`configuration_json` (MOA class names, MOA option letters such as `g`,
`c` for trees and `k` for kNN, or fugaxml class and parameter names).
Every `windowSize` instances new configurations are derived from the best
ones; the configuration with the best accuracy over the last window
predicts (`number_active_classifiers` > 1: the best ones vote, weighted by
their accuracy with `weight_classifiers`).

`base_classifiers` selects which algorithms of the file are used
(default: kNN, HoeffdingTree, HoeffdingAdaptiveTree); algorithms of the
file without a fugaxml implementation (e.g. `kNNwithPAWandADWIN`)
are skipped with a warning. Unlike CapyMOA, runs are reproducible
(`random_seed`) and `numberOfCores` trains the members in parallel
without changing the results.

| Method | What it does |
|---|---|
| `get_model_info() -> dict` | Ensemble, test ensemble and incumbent (fugaxml addition). |
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance)` | Train on one labelled instance. RuntimeError if the factory failed to build a configuration while doing so. |

## `BanditClassifier`

```python
BanditClassifier(schema: Schema = None, random_seed: int = 1, base_classifiers: list | None = None, config_file: str | None = None, metric: str = 'accuracy', policy: EpsilonGreedy = None, verbose: bool = False)
```

Bandit-based model selection for streaming classification.

Each candidate is an arm; at each training step the policy chooses the
arm(s) to train; the reward is the arm's cumulative accuracy after the
pull, and predictions come from the arm with the best mean reward
(Robbins 1952). The candidates are copies of `base_classifiers`;
`best_model` returns a copy of the current best one. `verbose` prints the
construction messages.

| Method | What it does |
|---|---|
| `get_model_info() -> dict[str, Any]` | Information about the current state (CapyMOA's keys; one `model_performances` entry per candidate). Performances are in the selection metric (`metric`, percent); `best_model_accuracy` is the accuracy of the best model whatever the metric. |
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance: Instance) -> None` | Update the model with one labelled instance (its features and its class index). |

## `BanditRegressor`

```python
BanditRegressor(schema: Schema | None = None, random_seed: int = 1, base_regressors: list | None = None, metric: str = 'rmse', policy: EpsilonGreedy | None = None)
```

Epsilon-greedy bandit over regressors, with the rules of
`BanditClassifier` (burn-in counted in rounds, seeded). The reward of a
pull is the arm's prequential metric as "higher is better" (-RMSE, -MAE
or R²); predictions come from the pulled arm with the best mean reward.

| Method | What it does |
|---|---|
| `get_model_info() -> dict[str, Any]` | The state of the bandit as a dict: number of models, index of the best arm, `metric`, the score and the number of pulls of every model, and the total of pulls. |
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |

## `EpsilonGreedy`

```python
EpsilonGreedy(epsilon: float = 0.1, burn_in: int = 100)
```

Epsilon-Greedy bandit policy for model selection.

Selects the best model with probability ``1 - epsilon`` and a random one
with probability ``epsilon``. During the first ``burn_in`` rounds every
model is trained.

Used by `BanditClassifier`, which runs the policy in Rust; once attached,
`arm_rewards`, `arm_counts`, `total_pulls` and `get_arm_stats()` report the
classifier's state. The methods below also work standalone.

| Method | What it does |
|---|---|
| `get_arm_stats()` | A dict with the lists "rewards" (sum per arm), "counts" (pulls per arm) and "means" (reward per pull). |
| `get_best_arm_idx(available_arms)` | Of `available_arms`, the arm with the highest mean reward so far (an arm never pulled has mean 0). |
| `initialize(n_arms, seed: int \| None = None)` | Initialize the policy with a given number of arms. |
| `pull(available_arms)` | Arms to pull this round (standalone use). |
| `update(arm, reward)` | Record the reward of a pulled arm (standalone use). |

## `SuccessiveHalvingClassifier`

```python
SuccessiveHalvingClassifier(schema: Schema | None = None, random_seed: int = 1, base_classifiers: list | None = None, config_file: str | None = None, max_instances: int | None = None, budget: int | None = None, eta: float = 2.0, min_models: int = 1, evaluation_metric: str = 'accuracy', verbose: bool = False, number_of_jobs: int | None = None)
```

Successive Halving Classifier for model selection in streaming scenarios.

Applies *Successive Halving* (Jamieson & Talwalkar, AISTATS 2016): all
candidates are tested then trained on each instance; at the end of each
rung the worst half (`1 - 1/eta`) is discarded and the remaining budget
is spread over the remaining rungs. Predictions come from the best model.

The candidates are copies of `base_classifiers` (classes are
instantiated with `schema`); `best_model` and `active_models` return
copies of the trained candidates. `number_of_jobs` (fugaxml only:
None/1 = one thread, -1 = all cores) trains the active candidates in
parallel; results do not depend on it. `verbose` prints the rung reports
when the classifier is trained instance by instance (`train`).

| Method | What it does |
|---|---|
| `get_model_info() -> dict[str, Any]` | Information about the current state of the classifier (CapyMOA's keys). |
| `predict(instance: Instance) -> int \| None` | Predicted class index, or None when the model casts no vote (e.g. before any training), as CapyMOA does. |
| `predict_proba(instance: Instance) -> np.ndarray \| None` | Normalised class probabilities, or None when there is no vote. |
| `save(path) -> None` | Save the whole learner (schema, parameters and model); load it back with `fugaxml.classifier.load`. |
| `train(instance)` | Train on one labelled instance. With `verbose`, reports when this instance ends a rung. |

## `SuccessiveHalvingRegressor`

```python
SuccessiveHalvingRegressor(schema: Schema | None = None, random_seed: int = 1, base_regressors: list | None = None, max_instances: int | None = None, budget: int | None = None, eta: float = 2.0, min_models: int = 1, metric: str = 'rmse', number_of_jobs: int | None = None)
```

Successive halving (Jamieson & Talwalkar 2016) over regressors, with
the rules of `SuccessiveHalvingClassifier`: all active candidates predict
then learn on each instance; at the end of each rung the worse
`1 - 1/eta` are discarded by their prequential `metric`; predictions come
from the candidate whose metric most recently became the best.

| Method | What it does |
|---|---|
| `get_model_info() -> dict[str, Any]` | The state of the selection as a dict: models still active and in total, the current rung, the budget (total, used and left), the best model's index and score, the score of every model under `metric`, and the best active models (at most five). |
| `predict(instance: Instance) -> float` | The predicted target of one instance, as a float. |
| `save(path) -> None` | Save the model to `path` with pickle. A file already there stays whole if the writing is interrupted. |
| `train(instance: Instance) -> None` | Update the model with one instance: its features and its target `y_value`. |
