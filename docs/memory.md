# Memory guarantees

A model that learns from a stream runs for as long as the stream does, so
what matters is not how much memory it takes today but whether it stops
growing. This page says, for every learner, what bounds its memory, and
shows the measurement.

## What is promised

1. **The memory of a learner does not depend on how many instances it has
   seen**, beyond the bound in the table below. No learner keeps the
   stream.
2. **The bound is a parameter that you can lower**, where the table names
   one.
3. **Where there is no bound, the table says so.** Ten tree learners for
   regression and boosting grow while their trees split, and `CSMOTE`
   keeps instances; they are listed under "Without a limit" with what was
   measured.

Sessions and pipelines have their own limits: `DelayedLabels` keeps at
most `max_pending` observations waiting for a label and `deduplicate`
identifiers; `EntityFeatures` keeps at most `max_entities` entities
([the stability report](reports/2026-12-23-stability.md) measures both over
two million instances).

## The four kinds of bound

- **Fixed by the schema.** Naive Bayes, the linear models and the
  baselines keep a few numbers per feature and class.
- **A window.** The nearest-neighbour learners and the anomaly detectors
  keep the last `window_size` (or `limit`) instances, or trees of a fixed
  size over them.
- **A byte limit per tree.** `HoeffdingTree`, `EFDT` and
  `HoeffdingAdaptiveTree` stop growing at `max_byte_size` (32 MiB by
  default): leaves are switched off, the least promising first. An
  ensemble of them is bounded by its number of trees times that limit,
  which with the defaults (100 trees) is 3.2 GiB, far above what the
  ensembles reached here.
- **Without a limit.** `FIMTDD`, `ORTO`, `ARFFIMTDD`,
  `AdaptiveRandomForestRegressor`, `SOKNL`, `SOKNLBT`,
  `StochasticGradientTree` (both), `StreamingGradientBoostedTrees` and
  `StreamingGradientBoostedRegression` have no byte limit, as in the
  libraries they follow: each leaf keeps statistics of the values it has
  seen until it splits. In the measurement they grow fast at the start and
  slowly afterwards, and the forests of 100 regression trees are large.
  Lower `ensemble_size` (or `boosting_iterations`) to make them smaller.

## The measurement

`python docs/reports/stability/memory.py --all --n 2000000`, 2026-12-30:
every public classifier, regressor and anomaly detector with its default
parameters, each in a process of its own, over 2,000,000 instances of six
features made as they go, with a change of concept every 250,000. The
figure is the resident memory of the process, read every tenth of the
stream; the interpreter with NumPy and the package takes about 40 MB of
it. "Second half" is the growth over the last million instances: a
learner with bounded memory that has reached its size shows zero.
Machine: 16 virtual cores (QEMU), 7.7 GiB, Linux 6.1, Python 3.11.2,
NumPy 2.4.6, FugaxML 0.9.0 plus the changes of the 1.0.0 branch (none of them in a learner). The raw
numbers are in `docs/reports/stability/memory_all.json`.

| Learner | MB at 10 % | at 50 % | at 100 % | Second half | Bounded by |
|---|---:|---:|---:|---:|---|
| `NaiveBayes` | 40.4 | 40.4 | 40.4 | +0.0 | fixed by the schema (features and classes) |
| `HoeffdingTree` | 40.4 | 41.4 | 42.0 | +0.6 | `max_byte_size` (32 MiB by default) |
| `AdaptiveRandomForestClassifier` | 70.4 | 80.9 | 80.9 | +0.0 | `ensemble_size` (100) times the `max_byte_size` of each tree (32 MiB) |
| `SGDClassifier` | 40.7 | 40.7 | 40.7 | +0.0 | fixed by the schema (features and classes) |
| `PassiveAggressiveClassifier` | 40.6 | 40.6 | 40.6 | +0.0 | fixed by the schema (features and classes) |
| `EFDT` | 40.5 | 41.1 | 41.4 | +0.3 | `max_byte_size` (32 MiB by default) |
| `HoeffdingAdaptiveTree` | 41.1 | 41.1 | 41.1 | +0.0 | `max_byte_size` (32 MiB by default) |
| `StochasticGradientTree` | 44.5 | 43.5 | 44.5 | +1.1 | no parameter: it grows while the trees split |
| `OnlineBagging` | 45.6 | 102.5 | 145.8 | +43.3 | `ensemble_size` (100) times the `max_byte_size` of each tree (32 MiB) |
| `MajorityClass` | 40.6 | 40.6 | 40.6 | +0.0 | fixed by the schema (features and classes) |
| `NoChange` | 40.5 | 40.5 | 40.5 | +0.0 | fixed by the schema (features and classes) |
| `KNN` | 40.8 | 40.8 | 40.8 | +0.0 | its window: `window_size` |
| `WeightedkNN` | 40.8 | 40.8 | 40.8 | +0.0 | its window: `limit` |
| `StreamingRandomPatches` | 158.1 | 341.5 | 368.2 | +26.8 | `ensemble_size` (100) times the `max_byte_size` of each tree (32 MiB) |
| `OnlineAdwinBagging` | 46.3 | 75.3 | 80.6 | +5.3 | `ensemble_size` (100) times the `max_byte_size` of each tree (32 MiB) |
| `SAMkNN` | 42.3 | 42.3 | 36.4 | -5.9 | its window: `limit` |
| `OzaBoost` | 42.3 | 52.5 | 59.4 | +6.9 | `boosting_iterations` (10) times the `max_byte_size` of each tree |
| `DynamicWeightedMajority` | 40.7 | 40.7 | 40.7 | +0.0 | `max_experts`, each a Naive Bayes |
| `OnlineSmoothBoost` | 42.6 | 60.5 | 74.3 | +13.8 | `boosting_iterations` (100) times the `max_byte_size` of each tree |
| `LeveragingBagging` | 54.8 | 151.3 | 156.0 | +4.7 | `ensemble_size` (100) times the `max_byte_size` of each tree (32 MiB) |
| `StreamingGradientBoostedTrees` | 1755.9 | 2439.3 | 2444.1 | +4.7 | no parameter: it grows while the trees split |
| `TargetMean` | 40.8 | 40.8 | 40.8 | +0.0 | fixed by the schema (features and classes) |
| `FadingTargetMean` | 40.9 | 40.9 | 40.9 | +0.0 | fixed by the schema (features and classes) |
| `NoChange` (regressor) | 40.8 | 40.8 | 40.8 | +0.0 | fixed by the schema (features and classes) |
| `KNNRegressor` | 41.0 | 41.0 | 41.0 | +0.0 | its window: `window_size` |
| `SGDRegressor` | 40.9 | 40.9 | 40.9 | +0.0 | fixed by the schema (features and classes) |
| `PassiveAggressiveRegressor` | 40.7 | 40.7 | 40.7 | +0.0 | fixed by the schema (features and classes) |
| `FIMTDD` | 61.4 | 64.6 | 65.6 | +1.0 | no parameter: it grows while the trees split |
| `ORTO` | 69.1 | 75.6 | 84.2 | +8.6 | no parameter: it grows while the trees split |
| `ARFFIMTDD` | 47.4 | 69.5 | 68.3 | -1.3 | no parameter: it grows while the trees split |
| `StochasticGradientTree` (regressor) | 45.4 | 75.6 | 90.8 | +15.1 | no parameter: it grows while the trees split |
| `AdaptiveRandomForestRegressor` | 2026.1 | 2538.0 | 2543.7 | +5.7 | no parameter: it grows while the trees split |
| `SOKNLBT` | 47.5 | 69.9 | 69.2 | -0.7 | no parameter: it grows while the trees split |
| `StreamingGradientBoostedRegression` | 617.2 | 1747.3 | 1784.6 | +37.3 | no parameter: it grows while the trees split |
| `ShrubsRegressor` | 40.8 | 40.8 | 40.8 | +0.0 | `l_ensemble_reg` (the trees kept, 32) and `batch_size` |
| `AdaptiveInterval` | 61.9 | 64.5 | 65.8 | +1.3 | its window: `window`, and the regressor inside |
| `SOKNL` | 2095.4 | 2623.8 | 2639.9 | +16.0 | no parameter: it grows while the trees split |
| `HalfSpaceTrees` | 60.9 | 60.9 | 60.9 | +0.0 | its window: `window_size`, `number_of_trees`, `max_depth` |
| `OnlineIsolationForest` | 41.8 | 41.8 | 41.8 | +0.0 | its window: `window_size`, `num_trees` |
| `StreamingIsolationForest` | 45.3 | 45.3 | 45.3 | +0.0 | its window: `window_size`, `n_trees` |
| `RSHash` | 91.5 | 91.5 | 91.5 | -0.1 | fixed by the schema (features and classes) |
| `Loda` | 39.2 | 39.2 | 39.2 | +0.0 | its window: `window_size` |
| `RobustRandomCutForest` | 68.0 | 68.0 | 68.0 | +0.0 | its window: `tree_size`, `n_trees` |
| `IForestASD` | 41.9 | 41.9 | 42.2 | +0.3 | its window: `window_size`, `n_trees` |
| `AdaptiveIsolationForest` | 41.7 | 41.7 | 41.7 | +0.0 | its window: `window_size`, `n_trees` |
| `StreamRHF` | 41.6 | 41.6 | 41.6 | +0.0 | its window: `window_size`, `num_trees`, `max_height` |

`CSMOTE` is not in the table: it keeps every instance since the
proportions of the classes last changed, and its time per instance grows
with them, so the run of two million was stopped by hand after 82 minutes.
Over 200,000 instances it went from 43.1 MB at 10 % to
50.9 MB at 50 % and 61.4 MB at the end
(`memory_csmote_200k.json`), about 100 bytes per instance, in 437 seconds.
Use it on streams whose class proportions change, or reset it yourself.

## Reading the table

- 33 of the 46 learners change by less than 2 MB over the last million
  instances.
- The ensembles of classification trees still grow (`OnlineBagging` +43
  MB, `StreamingRandomPatches` +27 MB): their trees have not reached the
  byte limit on this stream. The limit, not this run, is the guarantee.
- `AdaptiveRandomForestRegressor`, `SOKNL` and
  `StreamingGradientBoostedTrees` take about 2.5 GB with 100 trees, and
  `StreamingGradientBoostedRegression` 1.8 GB. They grow by 5 to 37 MB
  over the last million instances. They have no limit; on a machine with
  little memory use fewer trees.
- A run with five of these learners at once on this machine (7.7 GiB) was
  killed by the system for lack of memory; the figures here come from a
  run of three at a time.

## Limits of this page

- One stream of six numeric features. More features, nominal features
  with many values or more classes make every learner larger; the bounds
  hold, the figures do not carry over.
- Resident memory includes what the allocator has not given back, so a
  figure can stay level after a model has shrunk.
- The PyTorch layer (`fugaxml.deep`, `fugaxml.foundation`) is not measured
  here: its memory is the network's, plus a replay buffer of `capacity`
  instances.
