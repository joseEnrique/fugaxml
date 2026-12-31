# `fugaxml.anomaly`

Anomaly detectors with CapyMOA's interface (`train`, `score_instance`).

## `AdaptiveIsolationForest`

```python
AdaptiveIsolationForest(schema: Schema, window_size: int = 256, n_trees: int = 100, height: int | None = None, seed: int | None = None, m_trees: int = 10, weights: float = 0.5)
```

Adaptive Isolation Forest (`capymoa.anomaly.AdaptiveIsolationForest`).
Scores in (0, 1); 0.5 during the first window. `seed=None` means seed 1,
as in CapyMOA.

| Method | What it does |
|---|---|
| `predict(instance: Instance)` | Raises NotImplementedError: these detectors only score (use `score_instance`). |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |

## `AnomalyDetector`

```python
AnomalyDetector(schema: Schema | None, random_seed: int = 1)
```

Base class: `train(instance)`, `score_instance(instance)`, `predict(instance)`.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int` | 1 (anomaly) when the score exceeds 0.5, else 0. |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |

## `HalfSpaceTrees`

```python
HalfSpaceTrees(schema: Schema | None = None, CLI: str | None = None, random_seed: int = 1, window_size: int = 250, number_of_trees: int = 25, max_depth: int = 15, anomaly_threshold: float = 0.5, size_limit: float = 0.1)
```

Half-Space Trees (`capymoa.anomaly.HalfSpaceTrees`). Features are
expected in [0, 1]; the score is 0.5 during the first window.

Two differences from MOA's implementation, on purpose (see
docs/DECISIONS.md): MOA counts the class attribute as one more dimension
(its trees can split on the true label of the instance being scored),
which this class never does; and MOA builds the trees with a bound that
leaks between subtrees, while here every subtree inherits the work space
of its parent, as in the paper.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int` | 1 (anomaly) when the score exceeds 0.5, else 0. |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |

## `IForestASD`

```python
IForestASD(schema: Schema, window_size: int = 2048, n_trees: int = 100, sample_size: int = 256, height_limit: int | None = None, random_state: int | None = None)
```

iForestASD (`capymoa.anomaly.IForestASD`): an Isolation Forest rebuilt
every `window_size` instances. Scores in (0, 1); 0.5 during the first
window. `random_state=None` means seed 1. Unlike CapyMOA, the generator
is not re-seeded at every rebuild (see docs/DECISIONS.md).

| Method | What it does |
|---|---|
| `predict(instance: Instance)` | Raises NotImplementedError: these detectors only score (use `score_instance`). |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |

## `Loda`

```python
Loda(schema: Schema, n_projections: int = 100, window_size: int = 256, max_bins: str | int = 'auto', random_state: int = 42)
```

Loda (`capymoa.anomaly.Loda`). Scores are average negative
log-likelihoods (>= 0, unbounded), and 0.0 during the first window.

| Method | What it does |
|---|---|
| `predict(instance: Instance)` | Raises NotImplementedError: these detectors only score (use `score_instance`). |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |

## `OnlineIsolationForest`

```python
OnlineIsolationForest(schema: Schema | None = None, random_seed: int = 1, num_trees: int = 32, max_leaf_samples: int = 32, growth_criterion: str = 'adaptive', subsample: float = 1.0, window_size: int | None = 2048, branching_factor: int = 2, split: str = 'axisparallel', n_jobs: int = 1)
```

Online Isolation Forest (`capymoa.anomaly.OnlineIsolationForest`).

Scores are in (0, 1], and 1.0 until the trees have their first split
(more than `max_leaf_samples` instances). `window_size=None` (or 0)
disables forgetting. Runs on one thread: `n_jobs` other than 1 is not
supported. `predict` returns None, as in CapyMOA.

| Method | What it does |
|---|---|
| `predict(instance: Instance)` | Always None: this detector only scores (use `score_instance`). |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |

## `RSHash`

```python
RSHash(schema: Schema, m: int = 300, s: int = 1000, w: int = 4, p: int = 10000, seed: int = 42)
```

RS-Hash with a sliding window (`capymoa.anomaly.RSHash`). Scores are in
[-log2(s + 1), 0], higher = more anomalous, and 0.0 until `s` instances
have been seen. The default parameters need 48 MB (`m * w * p` counters).

| Method | What it does |
|---|---|
| `predict(instance: Instance)` | Raises NotImplementedError: these detectors only score (use `score_instance`). |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |

## `RobustRandomCutForest`

```python
RobustRandomCutForest(schema: Schema, tree_size: int = 1000, n_trees: int = 100, random_state: int | None = 42, number_of_jobs: int | None = None)
```

Robust Random Cut Forest (`capymoa.anomaly.RobustRandomCutForest`).
The score is the average collusive displacement (>= 0, up to
`tree_size`), and 0.5 before any training. Unlike CapyMOA's, scoring
does not modify the model (see docs/DECISIONS.md). `predict` returns
None, as in CapyMOA.

`number_of_jobs` (as in the ensembles: None or 1 = one thread, -1 = all
cores) is used by the block routes (`fugaxml.evaluation`); the scores
do not depend on it.

| Method | What it does |
|---|---|
| `predict(instance: Instance)` | Always None: this detector only scores (use `score_instance`). |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |

## `StreamRHF`

```python
StreamRHF(schema: Schema, max_height: int = 5, num_trees: int = 100, window_size: int = 20, random_seed: int = 0, number_of_jobs: int | None = None)
```

StreamRHF (`capymoa.anomaly.StreamRHF`). Scores in [0, 1].

Two defects of CapyMOA's implementation are not reproduced: it recomputes the kurtosis from the incoming
instance alone (so the split feature is always "revised" to the last
one), and it inserts twice the instance that completes a window. Also,
CapyMOA's `predict` is inverted (0 when the score is above 0.5); here
`predict` returns 1 (anomaly) when the score is above 0.5.

`number_of_jobs` (as in the ensembles: None or 1 = one thread, -1 = all
cores) is used by the block routes (`fugaxml.evaluation`); the scores
do not depend on it.

| Method | What it does |
|---|---|
| `predict(instance: Instance) -> int` | 1 if the score of the instance is above 0.5, otherwise 0. |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |

## `StreamingIsolationForest`

```python
StreamingIsolationForest(schema: Schema, window_size: int = 256, n_trees: int = 100, height: int | None = None, seed: int | None = None, number_of_jobs: int | None = None)
```

Streaming Isolation Forest (`capymoa.anomaly.StreamingIsolationForest`).
Scores in (0, 1); 0.5 until `window_size` instances have been seen.
`seed=None` means seed 1 (CapyMOA then seeds from the system clock).

`number_of_jobs` (as in the ensembles: None or 1 = one thread, -1 = all
cores) is used by the block routes (`fugaxml.evaluation`); the scores
do not depend on it.

| Method | What it does |
|---|---|
| `predict(instance: Instance)` | Raises NotImplementedError: these detectors only score (use `score_instance`). |
| `score_instance(instance: Instance) -> float` | Anomaly score of one instance, without learning from it (higher = more anomalous). |
| `score_then_train(instance: Instance) -> float` | The score of `instance`, then learning from it: the same as `score_instance` followed by `train`, in one call that shares the work the two have in common. |
| `train(instance: Instance) -> None` | Update the detector with the features of one instance (the label is not used). |
