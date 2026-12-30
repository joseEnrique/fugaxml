# `fugaxml`

fugaxml: online machine learning with a Rust core.

## `AdaptiveModelSelection`

```python
AdaptiveModelSelection(models, *, window_size=Ellipsis, top_m=Ellipsis, metric='accuracy', drift_delta=Ellipsis, min_window=50, reset_worst=0, n_jobs=1)
```

Adaptive model selection over copies of `models` (fugaxml's own
selector: every candidate on every instance, drift-aware window, optional
weighted vote of the `top_m` best). Results do not depend on `n_jobs`.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `model(/, i)` | Copy of candidate model `i`, in the order of `models`. Raises ValueError if `i` is out of range. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `state(/)` | State of the selector as a dict: "n_models" and "seen", per model the "scores" and "accuracies", the "ranking" and "best_index", the drift counters ("n_drifts", "n_resets", "drift_points") and the window policies ("horizon", "policies", "policy_scores", "chosen_policy"). |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `AdaptiveRandomForest`

```python
AdaptiveRandomForest(n_features, n_classes, categorical=None, *, n_models=100, max_features=None, lambda_=6.0, drift_delta=0.001, warning_delta=0.01, weighted_vote=True, drift_detection=True, background_learner=True, n_jobs=1, seed=1, grace_period=50.0, split_confidence=0.01, tie_threshold=0.05, split_criterion='info_gain', leaf_prediction='nba', nb_threshold=0.0, binary_splits=False, no_pre_prune=False, numeric_bins=10, max_bytes=Ellipsis, memory_estimate_period=2000000, stop_mem_management=False, max_depth=None, nb_zero_fallback=False, missing_split='weighted', subspace_per_tree=False)
```

Adaptive Random Forest. Defaults equal MOA's `AdaptiveRandomForest`
(100 trees, 60% of the features per leaf, lambda 6, ADWIN 1e-3 / 1e-2,
trees with grace period 50 and split confidence 0.01).

`max_features`: float in (0, 1] = fraction, int = count, "sqrt" =
round(sqrt(M)) + 1, "all". `n_jobs`: 1 sequential, 0 all cores.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `Adwin`

```python
Adwin(delta=0.002, clock=32)
```

ADWIN change detector (port of MOA's implementation).

| Method | What it does |
|---|---|
| `from_bytes(data)` | Rebuild a detector from the bytes of `to_bytes()`. |
| `reset(/)` | Forget all state (the parameters are kept). |
| `to_bytes(/)` | The detector state as bytes (see `Adwin.from_bytes`). |
| `update(/, value)` | Add one value; True if the window shrank (change in the mean). |
| `update_many(/, values)` | Add every value of a float64 array; returns the indices (int64) at which a change was detected. |

## `AdwinBagging`

```python
AdwinBagging(base, *, n_models=10, lambda_=1.0, delta=0.002, seed=1)
```

Online bagging with one ADWIN per member; when a member's error grows,
the worst member is reset. `lambda_=1` is OzaBagAdwin, `lambda_=6` is
Leveraging Bagging. `base` is an untrained NaiveBayes or HoeffdingTree.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `AnomalyDetector`

```python
AnomalyDetector(kind, n_features, **params)
```

Anomaly detector: `AnomalyDetector(kind, n_features, **params)`. Higher
score = more anomalous; detectors never see a label.

Kinds and parameters (defaults are CapyMOA's; all take `seed`=1):
"online_isolation_forest" (`num_trees`=32, `max_leaf_samples`=32,
`growth_criterion`="adaptive"/"fixed", `subsample`=1.0,
`window_size`=2048 (0 = no forgetting), `branching_factor`=2),
"streaming_isolation_forest" (`window_size`=256, `n_trees`=100,
`height`=None), "iforest_asd" (`window_size`=2048, `n_trees`=100,
`sample_size`=256, `height`=None), "adaptive_isolation_forest"
(`window_size`=256, `n_trees`=100, `height`=None, `m_trees`=10,
`weights`=0.5), "rs_hash" (`m`=300, `s`=1000, `w`=4, `p`=10000), "loda"
(`n_projections`=100, `window_size`=256, `max_bins`=None),
"robust_random_cut_forest" (`tree_size`=1000, `n_trees`=100),
"stream_rhf" (`max_height`=5, `num_trees`=100, `window_size`=20).

| Method | What it does |
|---|---|
| `from_bytes(data)` | Rebuild a detector from the bytes of `to_bytes()`. |
| `learn(/, X)` | Learns from every row of `X`, in order. |
| `learn_one(/, x)` | Update the detector with one row (float64 vector of `n_features` finite values). |
| `reset(/)` | Forget everything learned (the configuration is kept). |
| `score(/, X)` | Scores of every row of `X` (the model is not modified). |
| `score_one(/, x)` | Anomaly score of one row, without learning from it (higher = more anomalous). The values must be finite. |
| `score_then_learn(/, X)` | Scores every row and then learns from it (prequential order); returns the scores. |
| `score_then_learn_one(/, x)` | The score of one row, then learning from it. |
| `set_jobs(/, n_jobs)` | Threads for the block route of the detectors that can use them (1 = sequential, 0 = one per core). Not saved with the model. |
| `to_bytes(/)` | The whole detector (configuration and learned state) as bytes; `AnomalyDetector.from_bytes` rebuilds it. |

## `AutoClass`

```python
AutoClass(algorithms, factory, *, window_size=1000, ensemble_size=10, new_configurations=10, keep_current_model=True, lambda_=0.05, prevent_algorithm_death=True, keep_global_incumbent=True, keep_algorithm_incumbents=True, keep_initial_configurations=True, use_test_ensemble=True, reset_probability=0.01, active_classifiers=1, weight_classifiers=False, seed=0, n_jobs=1)
```

AutoClass (Bahri & Georgantas 2023). `algorithms`: one list per
algorithm of `(kind, value, lo, hi)` tuples, kind in "integer", "float",
"fixed"; `factory(algorithm_index, params)` returns a native classifier.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `model(/, i, candidate=False)` | Copy of ensemble member `i` (`candidate=True`: of the test ensemble). |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `set_factory(/, factory)` | Attach the model factory (needed after loading a saved model). |
| `state(/)` | State as a dict: "ensemble" and "candidates" (one dict per member with its "algorithm", "params", "performance", "window_correct" and "is_default"), "incumbent", "active_members", "instances_seen" and "windows". |
| `take_factory_error(/)` | First error raised by the factory since the last call (and clear it). |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `BanditClassifier`

```python
BanditClassifier(models, *, epsilon=0.1, burn_in=100, seed=1, metric='accuracy')
```

Epsilon-greedy bandit over copies of `models` (CapyMOA's `BanditClassifier`).

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `model(/, i)` | Copy of candidate model `i`, in the order of `models`. Raises ValueError if `i` is out of range. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `state(/)` | State of the bandit as a dict: per model the "rewards", "counts", "accuracies" and "scores", plus "n_models", "total_pulls", "rounds", "best_arm" and "best_index". |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `CSMOTE`

```python
CSMOTE(base, *, neighbors=5, threshold=0.5, min_size_allowed=100, drift_detection=True, seed=1)
```

C-SMOTE for imbalanced binary streams: the base learner (an untrained
NaiveBayes or HoeffdingTree) also receives synthetic instances of the
class that is behind until both classes are balanced to `threshold`.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `Classifier`

```python
Classifier(...)
```

Common interface of all classifiers. Not constructible directly.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `Clusterer`

```python
Clusterer(kind, n_features, **params)
```

Stream clusterer: `Clusterer(kind, n_features, **params)`.

Kinds and parameters (defaults are CapyMOA's): "clustream"
(`time_window`=1000, `max_num_kernels`=100, `kernel_radi_factor`=2.0,
`k`=None: offline weighted k-means with k clusters, `n_init`=10 k-means
restarts, `seed`=1), "denstream" (`epsilon`=0.02, `beta`=0.2, `mu`=1.0,
`init_points`=1000, `offline`=2.0, `lambda_`=0.25, `speed`=100),
"clustree" (`horizon`=1000, `max_height`=8). Clusters are dicts with
"centers" (2-D array), "radii" and "weights".

| Method | What it does |
|---|---|
| `from_bytes(data)` | Rebuild a clusterer from the bytes of `to_bytes()`. |
| `learn(/, X)` | Learns every row of `X` in Rust. |
| `learn_one(/, x)` | Update the clustering with one point (float64 vector of `n_features` finite values; missing values are not accepted). |
| `learn_snapshots(/, X, every)` | Learns every row of `X` in Rust and returns a snapshot (dict with "instances", "micro" and "macro", None without offline step) every `every` instances, counted from the clusterer's creation as in CapyMOA's `ClusteringEvaluator`; `every=0` returns no snapshot. |
| `macro_clusters(/)` | Macro-clusters, or None when the clusterer has no offline step. |
| `micro_clusters(/)` | The current micro-clusters as a dict of arrays: "centers" (one row per cluster), "radii" and "weights". |
| `reset(/)` | Forget everything learned (the configuration is kept). |
| `to_bytes(/)` | The whole clusterer (configuration and learned state) as bytes; `Clusterer.from_bytes` rebuilds it. |

## `Detector`

```python
Detector(kind, **params)
```

Error-rate drift detector: `Detector(kind, **params)` with kind one of
"ddm", "eddm", "page_hinkley", "cusum", "hddm_a", "geometric_moving_average",
"ewma_chart", "stepd", "hddm_w", "rddm", "seed", "optwin". Parameters not given
take MOA's defaults.

| Method | What it does |
|---|---|
| `from_bytes(data)` | Rebuild a detector from the bytes of `to_bytes()`. |
| `optwin_tables(/)` | OPTWIN only: the pre-computed tables `(opt_cut, opt_phi, t_stats, t_stats_warning)`, indexed by window length. |
| `reset(/)` | Forget all state (the parameters are kept). |
| `to_bytes(/)` | The detector (parameters and state) as bytes; `Detector.from_bytes` rebuilds it. |
| `update(/, value)` | Feed one value; True if a drift is signalled at this step. |
| `update_many(/, values)` | Feed a float64 array; returns the indices (int64) of the detections. |

## `DynamicWeightedMajority`

```python
DynamicWeightedMajority(base, *, period=50, beta=0.5, theta=0.01, max_experts=10000)
```

Dynamic Weighted Majority. `base` is an untrained NaiveBayes or HoeffdingTree.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `EFDT`

```python
EFDT(n_features, n_classes, categorical=None, *, grace_period=200.0, min_samples_reevaluate=200, split_confidence=0.001, tie_threshold=0.05, split_criterion='info_gain', leaf_prediction='nba', nb_threshold=0.0, binary_splits=False, numeric_bins=10, nb_zero_fallback=True)
```

Extremely Fast Decision Tree (Hoeffding Anytime Tree): splits as soon as
the best attribute beats not splitting, and re-evaluates its split nodes
every `min_samples_reevaluate` instances.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `HalfSpaceTrees`

```python
HalfSpaceTrees(n_features, *, window_size=250, n_trees=25, max_depth=15, anomaly_threshold=0.5, size_limit=0.1, seed=1)
```

Half-Space Trees anomaly detector (features expected in [0, 1]; higher
score = more anomalous; 0.5 during the first window).

| Method | What it does |
|---|---|
| `from_bytes(data)` | Rebuild a detector from the bytes of `to_bytes()`. |
| `learn_one(/, x)` | Update the detector with one row (float64 vector of `n_features` values). |
| `reset(/)` | Forget everything learned (the configuration is kept). |
| `score_one(/, x)` | Anomaly score of one row, without learning from it (higher = more anomalous). |
| `score_then_learn(/, X)` | Scores every row and then learns from it (prequential order); returns the scores. |
| `score_then_learn_one(/, x)` | The score of one row, then learning from it. |
| `to_bytes(/)` | The whole detector (configuration and learned state) as bytes; `HalfSpaceTrees.from_bytes` rebuilds it. |

## `HoeffdingAdaptiveTree`

```python
HoeffdingAdaptiveTree(n_features, n_classes, categorical=None, *, grace_period=200.0, split_confidence=0.001, tie_threshold=0.05, split_criterion='info_gain', leaf_prediction='nba', nb_threshold=0.0, binary_splits=False, no_pre_prune=True, numeric_bins=10, seed=1, nb_zero_fallback=True)
```

Hoeffding Adaptive Tree: a Hoeffding Tree whose nodes monitor their error
with ADWIN and grow alternate subtrees that replace them after a drift.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `HoeffdingTree`

```python
HoeffdingTree(n_features, n_classes, categorical=None, *, grace_period=200.0, split_confidence=1e-07, tie_threshold=0.05, split_criterion='info_gain', leaf_prediction='nba', nb_threshold=0.0, binary_splits=False, no_pre_prune=False, numeric_bins=10, max_bytes=Ellipsis, memory_estimate_period=1000000, stop_mem_management=False, max_depth=None, seed=1, nb_zero_fallback=True, missing_split='weighted')
```

Hoeffding Tree (VFDT). Defaults equal MOA's `HoeffdingTree`, except for
the two fugaxml-specific switches: `nb_zero_fallback` and
`missing_split` ("weighted" default, "most_common", or "stop" = MOA),
which says what happens when the feature tested by a split is missing.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `KNN`

```python
KNN(n_features, n_classes, categorical=None, *, k=3, window_size=1000, weighted=False)
```

k-nearest neighbours over a sliding window (range-scaled Euclidean
distance; `weighted=True` weights votes by 1 / distance).

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `LinearClassifier`

```python
LinearClassifier(n_features, n_classes, categorical=None, *, loss='hinge', penalty=Ellipsis, alpha=0.0001, learning_rate='optimal', eta0=0.01, power_t=0.5, fit_intercept=True)
```

Linear classifier trained by SGD, one-vs-rest (scikit-learn's
`SGDClassifier.partial_fit` update). `loss`: "hinge", "log_loss",
"modified_huber", "squared_hinge", "perceptron". `penalty`: "l2" or None.
`learning_rate`: "optimal", "constant", "invscaling", "pa1", "pa2" (the
Passive-Aggressive rules, with `eta0` as the maximum step).

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `MajorityClass`

```python
MajorityClass(n_features, n_classes, categorical=None)
```

Predicts the most frequent class seen so far.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `Metrics`

```python
Metrics(n_classes)
```

Classification metrics with MOA-compatible definitions (fractions in
[0, 1]; multiply by 100 for MOA/CapyMOA percentages).

| Method | What it does |
|---|---|
| `accuracy(/)` | Fraction of instances predicted correctly; 0 when nothing has been scored. |
| `f1(...)` | Harmonic mean of the precision and the recall of `class`; 0 when both are 0. Raises ValueError if `class` is not a class index. |
| `from_bytes(data)` | Rebuild the metrics from the bytes of `to_bytes()`. |
| `kappa(/)` | Cohen's kappa: accuracy corrected for the agreement expected by chance. NaN when that chance agreement is 1. |
| `kappa_m(/)` | Kappa M: accuracy compared with that of a classifier that always predicts the majority class. |
| `kappa_t(/)` | Temporal kappa: accuracy compared with that of a classifier that always predicts the previous label. |
| `log_loss(/)` | Mean negative log of the probability given to the true class (natural logarithm); 0 when nothing has been scored. |
| `macro_f1(/)` | Mean F1 over the classes present in labels or predictions. |
| `macro_f1_all_classes(/)` | Mean F1 over all classes (MOA "F1 Score macro"). |
| `macro_precision(/)` | Mean of the precision of every class. |
| `macro_recall(/)` | Mean of the recall of every class. |
| `precision(...)` | Of the instances predicted as `class`, the fraction that were of it; 0 when the class was never predicted. Raises ValueError if `class` is not a class index. |
| `recall(...)` | Of the instances of `class`, the fraction predicted as it; 0 when the class never occurred. Raises ValueError if `class` is not a class index. |
| `roc_auc_hard(/)` | ROC AUC of the hard predictions of a binary problem (positive class = 1): the mean of the true positive rate and the true negative rate. NaN unless there are exactly two classes and both occur. |
| `to_bytes(/)` | The counts as bytes; `Metrics.from_bytes` rebuilds the object. |
| `update(/, y_true, y_pred, proba=1.0)` | Score one prediction. `proba` is the probability given to the true class (only used by the log loss). |

## `NaiveBayes`

```python
NaiveBayes(n_features, n_classes, categorical=None, smoothing=1.0)
```

Incremental Naive Bayes (Gaussian numeric features, smoothed categorical).

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `NoChange`

```python
NoChange(n_features, n_classes, categorical=None)
```

Predicts the label of the previous instance.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `OnlineSmoothBoost`

```python
OnlineSmoothBoost(base, *, n_models=100, gamma=0.1)
```

Online Smooth Boost. `base` is an untrained NaiveBayes or HoeffdingTree.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `OzaBag`

```python
OzaBag(n_features, n_classes, categorical=None, *, n_models=10, base='hoeffding_tree', lambda_=1.0, n_jobs=1, seed=1, grace_period=200.0, split_confidence=1e-07, tie_threshold=0.05, split_criterion='info_gain', leaf_prediction='nba', nb_threshold=0.0, binary_splits=False, no_pre_prune=False, numeric_bins=10, max_bytes=Ellipsis, memory_estimate_period=1000000, stop_mem_management=False, max_depth=None, smoothing=1.0, nb_zero_fallback=True, missing_split='weighted')
```

Online Bagging of `base` learners ("hoeffding_tree" or "naive_bayes").
Tree keyword arguments are the ones of `HoeffdingTree`.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `OzaBoost`

```python
OzaBoost(base, *, n_models=10, pure_boost=False, seed=1)
```

Online boosting (Oza & Russell). `base` is an untrained NaiveBayes or
HoeffdingTree.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `PrequentialEvaluator`

```python
PrequentialEvaluator(n_classes, window_size=0, store_predictions=False, snapshot_every=0, block=0)
```

Prequential evaluator that accumulates metrics across blocks.

For each row, in order: predict, update metrics, train. The whole loop
runs in Rust with the GIL released.

| Method | What it does |
|---|---|
| `process(/, model, X, y, sample_weight=None)` | Test-then-train `model` on the block `(X, y)` and accumulate metrics. |
| `summary(/)` | Everything above as one dict. |

## `Regressor`

```python
Regressor(kind, n_features, categorical=None, **params)
```

Regressor: `Regressor(kind, n_features, categorical=None, **params)`.

Kinds and parameters: "target_mean" (`fading`, default 1.0 = plain mean),
"no_change", "knn" (`k`=3, `window_size`=1000, `median`=False), "linear"
(`loss`: "squared_error", "huber", "epsilon_insensitive",
"squared_epsilon_insensitive"; `penalty`: "l2"/None; `alpha`, `epsilon`,
`learning_rate`: "invscaling", "constant", "optimal", "pa1", "pa2";
`eta0`, `power_t`, `fit_intercept`; defaults are scikit-learn's
`SGDRegressor`).

| Method | What it does |
|---|---|
| `adaptive_selection(models, *, window_size=Ellipsis, top_m=Ellipsis, metric='rmse', drift_delta=Ellipsis, min_window=50, reset_worst=0, n_jobs=1)` | Adaptive model selection over copies of the native regressors `models`. |
| `bandit(models, *, epsilon=0.1, burn_in=100, seed=1, metric='rmse')` | Epsilon-greedy bandit over copies of the native regressors `models`. |
| `describe(/)` | Internal state of a tree regressor, one line per node (None for the other kinds). For tests and debugging; the format may change. |
| `from_bytes(data)` | Rebuild a regressor from the bytes of `to_bytes()`. |
| `info(/)` | Extra information of the tree regressors (None for the other kinds): node counts, trees of an option tree, drifts and warnings of a forest. |
| `learn(/, X, y)` | Update the model with a block: `X` has one row per sample and `y` one finite target per row. Every sample has weight 1. |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector of `n_features` values; `y`: the target, which must be finite; `weight`: finite and >= 0. |
| `predict(/, X)` | Predicted targets of a block `X`, one per row (float64 array). |
| `predict_one(/, x)` | Predicted target of one sample (float64 vector of `n_features` values). |
| `prequential(/, X, y, window_size=0, store_predictions=False, block=0)` | Prequential (predict, score, train) evaluation of one block in Rust. Returns a dict: the cumulative metrics plus "windows" (list of dicts) and, if requested, "predictions". |
| `reset(/)` | Forget everything learned (the configuration is kept). |
| `selector_model(/, i)` | Copy of candidate `i` of an AutoML regressor. |
| `selector_state(/)` | State of an AutoML regressor (None for the other kinds). |
| `successive_halving(models, *, max_instances=None, budget=None, eta=2.0, min_models=1, n_jobs=1, metric='rmse')` | Successive halving over copies of the native regressors `models`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes; `Regressor.from_bytes` rebuilds it. |

## `SAMkNN`

```python
SAMkNN(n_features, n_classes, categorical=None, *, k=5, limit=5000, min_stm_size=50, relative_ltm_size=0.4, stm_error='incremental', nominal_as_numeric=False, seed=1)
```

Self-adjusting memory kNN (SAM-kNN). `stm_error` is "incremental"
(default) or "recalculate" (exact); `nominal_as_numeric=True` compares nominal
features by the number of their category, as MOA does.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `ltm(/)` | Long-term memory as (rows, labels). |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `stm(/)` | Short-term memory as (rows, labels), oldest first. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `SlidingMetrics`

```python
SlidingMetrics(n_classes, window)
```

Metrics over the last `window` instances (MOA's windowed evaluator).

| Method | What it does |
|---|---|
| `from_bytes(data)` | Rebuild the sliding metrics from the bytes of `to_bytes()`. |
| `snapshot(/)` | Metrics of the instances currently in the window. |
| `to_bytes(/)` | The window and its counts as bytes; `SlidingMetrics.from_bytes` rebuilds the object. |
| `update(/, y_true, y_pred)` | Score one prediction; once the window is full the oldest one leaves it. Raises ValueError if a class index is outside `0..n_classes`. |

## `StochasticGradientTree`

```python
StochasticGradientTree(n_features, n_classes, categorical=None, *, grace_period=200, lambda_=0.1, warm_start=1000, confidence=1e-06, disable_resplits=False)
```

Stochastic Gradient Tree classifier (Gouk et al., ACML 2019): a tree grown
from the gradients of the logistic (two classes) or softmax loss.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `StreamingGradientBoostedTrees`

```python
StreamingGradientBoostedTrees(n_features, n_classes, categorical=None, **params)
```

Streaming Gradient Boosted Trees (Gunasekara et al., 2024): boosting of
streaming regressors with the logistic loss, one chain per class.
Parameters as the "sgbr" kind of `Regressor` (`base`: "fimtdd",
"bagged_fimtdd" or "sgt", `base_params`: dict, `bag_size`,
`boosting_iterations`, `percentage_of_features`, `learning_rate`,
`disable_one_hot`, `multiply_hessian_by`, `skip_training`, `seed`).

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `SuccessiveHalving`

```python
SuccessiveHalving(models, *, max_instances=None, budget=None, eta=2.0, min_models=1, n_jobs=1, metric='accuracy')
```

Successive halving over copies of `models` (CapyMOA's
`SuccessiveHalvingClassifier`). Results do not depend on `n_jobs`.

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `model(/, i)` | Copy of model `i` with its current state. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `state(/)` | State used by `get_model_info()`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `WeightedKNN`

```python
WeightedKNN(n_features, n_classes, categorical=None, *, k=10, limit=1000)
```

MOA's WeightedkNN: Euclidean distance without scaling over a sliding
window of `limit` instances; each of the `k` nearest neighbours votes with
its age weight (1 for the oldest instance of the window, 2 for the newest).

| Method | What it does |
|---|---|
| `learn(/, X, y, sample_weight=None)` | Train on every row of `X` in order (no predictions). |
| `learn_one(/, x, y, weight=1.0)` | Update the model with one sample. `x`: float64 vector; `y`: class index. |
| `predict(/, X)` | Predicted class of every row of `X` (uint32 array). |
| `predict_one(/, x)` | Most probable class for one sample (0 before any training). |
| `predict_proba(/, X)` | Class probabilities of every row of `X` (float64, shape `(n, n_classes)`). |
| `predict_proba_one(/, x)` | Class probabilities for one sample (uniform before any training). |
| `prequential(/, X, y, sample_weight=None, window_size=0, store_predictions=False)` | Prequential (test-then-train) evaluation of one block, entirely in Rust. Returns a dict with cumulative metrics for this call. Use `PrequentialEvaluator` to accumulate metrics across several blocks. |
| `reset(/)` | Forget everything learned (configuration and seed are kept). |
| `save(/, path)` | Save the model to a file; load it back with `fugaxml.load(path)`. |
| `to_bytes(/)` | The whole model (configuration and learned state) as bytes. |
| `vote_one(/, x)` | Class probabilities for one sample, or `None` when the model has no information for it (untrained model, or a leaf that casts no vote). |

## `auc`

```python
auc(scores, labels)
```

Area under the ROC curve of `scores` (float64) against 0/1 `labels`
(1 = anomaly); ties count as half. NaN if one class is absent.

## `from_bytes`

```python
from_bytes(data)
```

Rebuild a classifier from `model.to_bytes()`.

## `load`

```python
load(path)
```

Load a classifier saved with `model.save(path)`.

## `read_arff`

```python
read_arff(path)
```

Read a dense ARFF file (class = last attribute). Returns `(X, y, info)`:
float64 C-contiguous `X` (categorical values as indices, NaN = missing),
uint32 `y`, and a dict with `n_features`, `n_classes`, `categorical`
(ready to pass to the model constructors), names and categories.

## `read_csv`

```python
read_csv(path, class_index=Ellipsis, nominal=None, delimiter=',')
```

Read a CSV with a header row. Returns `(X, y, info)` like `read_arff`.

Feature columns whose values all parse as numbers are numeric; the others
(and those listed in `nominal`, by column position) are nominal. Class
labels are strings; categories and labels are indexed in sorted order.
Empty cells, `?`, `NA` and `NaN` are missing values.
