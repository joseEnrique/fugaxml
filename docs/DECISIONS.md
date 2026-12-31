# Technical decisions

A brief record of the decisions that affect behavior, performance or
equivalence with MOA/CapyMOA. The reference for each algorithm is the MOA
source code (branch `master`, commit `35dbb1f`, read on 2026‑11‑27) and, where
applicable, the original paper.

## 1. Architecture

```
crates/fugaxml        Rust core (no unsafe: #![forbid(unsafe_code)])
  schema.rs               explicit Schema: Numeric | Categorical(cardinality), n_classes
  rng.rs                  own xoshiro256++, one generator per component
  observers.rs            GaussCell + ObserverSet: statistics per (attribute, class)
  naive_bayes.rs          NB = class weights + one ObserverSet
  tree.rs                 Hoeffding Tree; leaves reuse ObserverSet and the NB
  drift.rs                DriftDetector trait, Adwin, AdwinChangeDetector
  ensemble.rs             OzaBag<C: Classifier>, AdaptiveRandomForest
  eval.rs                 metrics and prequential evaluation
  data.rs                 ARFF/CSV and synthetic generators
  bin/fugaxml.rs      experiment CLI
  persist.rs              model saving and loading (serde + postcard)
crates/fugaxml-py     PyO3 0.30 + rust-numpy 0.30 bindings (abi3, Python >= 3.9)
python/fugaxml        Python package: array API + CapyMOA-style layer
```

* **A single `Classifier` trait** (`learn`, `votes_into`, `predict_proba_into`,
  `predict`, `test_then_train`, `prequential_block`, `reset`, `model_bytes`) and
  a `DriftDetector` trait. Predictions are written into a caller-provided
  buffer: the hot path does not allocate.
* **Reuse**: `ObserverSet` is the only implementation of per-attribute
  statistics; it is used by NB and by the tree leaves. The tree is the base
  learner of OzaBag (generic) and of ARF. ADWIN is ARF's detector.
* **Instances**: dense `&[f64]`; categoricals as an integer index stored in
  `f64`; `NaN` = missing. `f64` precision throughout.
* **Arena tree with indices**: `Vec<Node>` (32 bytes per node, contiguous
  children) for routing and a separate `Vec<Leaf>` for the statistics. Each
  leaf has three pools (distribution, numeric cells, categorical tables)
  instead of one object per (attribute, class) as in MOA.
* **Validation at the boundary**: per-sample methods do not validate (the
  trait documents this); `Schema::validate_block` validates once per block and
  is used by the evaluator and the bindings. Since there is no `unsafe`, an
  invalid input can cause a `panic`, never undefined behavior.
* **Per-component RNG**: each ensemble member derives its generator from
  `(seed, index)`. Consequence: results do not depend on the number of threads
  or on how the stream is split into blocks.

## 2. Prediction and training semantics in ensembles

OzaBag and ARF members do not read each other's state (vote, Poisson weight,
detectors and hit counter are per tree). Therefore "for each sample, for each
tree" and "for each tree, for each sample" produce exactly the same states and
votes. `prequential_block` uses the second order in blocks of 256 rows: each
tree walks through the block (votes and then trains, sample by sample) with
its hot nodes in cache, optionally on its own thread (rayon), and then the
votes are summed per sample in tree order.

Guarantee checked by tests (`tests/ensembles.rs`): the probabilities are
**bit-for-bit identical** between the per-sample API, the block API with one
thread and with several threads, and with any splitting of the stream. Temporal
order is respected: the vote for sample *t* only uses labels `< t`.

MOA, by contrast, synchronizes all trees at every instance (`invokeAll`),
which limits its scaling with threads.

## 3. Fidelity to MOA

Deliberately replicated:

| Aspect | Replicated detail |
|---|---|
| Gaussian estimator | weighted recurrence of `GaussianEstimator`; variance `var_sum/(w-1)`; density 1 at the mean and 0 elsewhere if the variance is 0 |
| Numeric observer | `GaussianNumericAttributeClassObserver`: 10 equally spaced candidates between the observed minimum and maximum, split by normal CDF with the per-class shortcuts `thr < min` / `thr >= max` |
| Nominal observer | multiway split and binary `value == v`; the first candidate wins ties within an attribute |
| Criteria | information gain (with `minBranchFrac = 0.01`, range `log2(number of classes seen)`) and Gini, same formulas |
| Split decision | null candidate (pre-pruning), stable order ⇒ the last candidate wins ties, Hoeffding bound with the leaf weight, `tieThreshold` |
| Leaves | MC, NB (`nbThreshold`), adaptive NB with weighted counters; children inherit the estimated distribution of the split |
| Missing values | observers ignore `NaN`; an instance without the value of the test stays at the internal node: it is predicted with that node's distribution and not used for training |
| Memory | `enforceTrackerLimit`/`estimateModelByteSizes`: deactivate the least promising leaves, `stopMemManagement` |
| ADWIN | port of `ADWIN.java`: 6 buckets per row, `clock = 32`, minimum window 10, minimum subwindows 5, same cut expression; `AdwinChangeDetector` only signals increases of the mean, like `ADWINChangeDetector` |
| Poisson | algorithm of `MiscUtils.poisson` |
| ARF | order test → Poisson → train → (background tree with weight without Poisson) → warning detector → drift detector, using the prediction *after* training; vote weighted by accuracy in percent (unscaled if it is 0); rounding rules of `mFeaturesMode` |

### Known functional differences

1. **NB in the log domain.** MOA multiplies densities; with many attributes
   the product underflows to 0 for every class. Here logarithms are
   accumulated and normalized with a stable softmax. Same argmax except in the
   underflow cases.
2. **Zero likelihood for every class** (typical in young leaves with variance
   0). MOA returns all-zero votes: a lone tree then predicts class 0, an
   ensemble ignores the tree, and the adaptive-NB counter records "NB
   predicted 0". By default this library falls back to the leaf's majority
   class (`nb_zero_fallback = true`). With `nb_zero_fallback = false` you get
   MOA's behavior. Measured on `rbf20` (200k): HT default 0.8607, MOA mode
   0.8604, CapyMOA 0.8603; on `sea` and `mixed` MOA mode matches CapyMOA to
   four decimals (0.8472 and 0.9062).
3. **ARF subspaces.** In MOA all the trees in the forest (and their
   replacements) are copies of one prototype and start with **the same
   `classifierRandom` state**: they all draw the same sequence of attribute
   subspaces (verified by reflection: the roots of all trees observe exactly
   the same attributes, with any seed). The trees differ only by their Poisson
   weights. Here each tree has its own generator, as described in the ARF
   paper. The forest is more diverse and, on `rbf20`, noticeably more accurate
   during the first few thousand instances.
4. **Random streams.** The same seed does not produce the same numbers in Java
   (`java.util.Random`) and in Rust (xoshiro256++). Poisson draws and
   subspaces are statistically equivalent but not identical: ensembles are
   compared by means over several seeds, not instance by instance. OzaBag also
   uses one generator per member (MOA, a shared one).
5. **Categorical smoothing.** Per-class Laplace:
   `(n+s)/(total + s·k_c)`, where `k_c` is the number of categories seen with
   that class (if the class has not seen any yet, `s·schema cardinality`) and
   `s` is configurable.
   **Uninformative leaves in forests.** In ARF a leaf whose Naive Bayes has no
   usable information (all likelihoods zero) abstains instead of voting its
   majority class (`nb_zero_fallback=False` by default in the forest; the
   standalone Hoeffding Tree still votes the majority class): the other trees
   decide. Measured against CapyMOA: Airlines 50k, mean of 3 seeds, 0.6666 vs
   0.6605; Electricity 0.9081 vs 0.9009; full Covertype, 1 seed, 0.9518 vs
   0.9480.
6. **Memory budget.** Same algorithm, but using the size in bytes of our
   structures (MOA measures Java objects with `SizeOf`). The same 32 MiB
   budget allows larger trees here. The counter for `memory_estimate_period`
   counts instances (MOA: exact accumulated weight).
   **Fix of 2026‑11‑28 (fidelity, not a difference).** The range of the
   information gain in the Hoeffding bound is `log2` of the length of the
   leaf's class vector. MOA creates each child leaf with a vector as long as
   the highest class index present in its branch; here the parent's length was
   inherited, so branches with few classes took longer to split. On synthetic
   data this was not noticeable; on Covertype (7 very unevenly distributed
   classes) the tree stayed at 17 nodes vs MOA's 41 at 100,000 instances, with
   0.7706 accuracy vs 0.8058 on the full dataset. Fixed (`branch_dist_lens`):
   341 nodes vs 339 and 0.8074 (MOA mode) / 0.8078 (default). It was caught by
   the comparison on real data, not by the tests.
7. **Missing value in the attribute of a split node** (`missing_split`).
   MOA stops the instance at the node: it predicts with the class distribution
   the node had when it split and **does not use it for training**. By default
   here (`Weighted`) the prediction averages those of all branches, weighted by
   the weight each one received when the split was made (as in C4.5), and
   training follows the heaviest branch (as in River). `MostCommon` also uses
   the heaviest branch for prediction; `Stop` is MOA. It only affects instances
   with missing values in a split attribute: on data without missing values the
   result is bit-for-bit identical and the fast path does not change. Measured
   with the Hoeffding Tree on `mixed` (200k rows, 5 % missing cells): `Stop`
   0.9065, `MostCommon` 0.9163, `Weighted` 0.9190 (CapyMOA 0.9062, River
   0.9090). With other seeds and 2 %, 15 % and 30 % missing values, the
   improvement of `Weighted` over `Stop` was 0.006, 0.025 and 0.041. In `Stop`
   mode (plus `nb_zero_fallback = false`) the predictions match CapyMOA's 100 %
   in the test with 10 % missing values (`test_compat.py`).
8. **Naive Bayes and nominal attributes vs River.** River's `GaussianNB` does
   not distinguish nominals: it treats the category code as a normally
   distributed number. fugaxml and MOA use smoothed frequencies. On
   `mixed` this gives River 0.7951 accuracy vs 0.7831; declaring the same
   columns as numeric, fugaxml gets exactly 0.7951, but with worse log loss
   (0.610 vs 0.568). It is not a better model, it is a different assumption
   that happens to be right slightly more often on that dataset; it is chosen
   through the schema.
9. **Not implemented:** `removePoorAtts`, instance weights in ARFF,
   sparse ARFF, regression.
10. **Macro-F1.** Mean of the per-class F1 over the classes present in labels
   or predictions. MOA reports something else (F1 of macro precision and macro
   recall), so in the benchmarks it is recomputed the same way for all
   libraries from the predictions.

## 4. Evaluation

* Strict prequential: predict → metrics → train, per sample, inside Rust
  (`PrequentialEvaluator::process`), with the GIL released from Python.
* Before receiving any examples a model returns the uniform distribution and
  class 0; that prediction counts in the metrics like any other.
* Log loss in nats with the probability of the true class clipped to
  `[1e-15, 1 − 1e-15]`.
* Fixed-size *tumbling* windows; each instance counts 1 regardless of its
  training weight.
* `elapsed` includes block validation.

## 5. Optimizations and how they were justified

The machine has no `perf`, so profiling was done with Criterion
(`cargo bench`, baseline saved before optimizing) and by elimination with the
CLI. RBF stream with 20 attributes and 5 classes; instances per second, one
thread:

| Benchmark | Initial | Final | Change |
|---|---:|---:|---|
| `naive_bayes/predict` | 1.15 M | 2.31 M | ×2.0 |
| `naive_bayes/learn` | 14.6 M | 9.8 M | ×0.67 |
| `naive_bayes/prequential` | 1.06 M | 1.88 M | ×1.8 |
| `hoeffding_tree_nba/prequential` | 0.91 M | 2.00 M | ×2.2 |
| `ozabag_10/prequential` | 62 k | 142 k | ×2.3 |
| `arf_10/prequential` | 54 k | 70 k | ×1.3 |

1. **Gaussian likelihood without per-cell divisions or logarithms.** The
   profile showed that NB prediction (which in an adaptive-NB tree is also
   evaluated at every training step) dominated: one `ln` and two divisions per
   (attribute, class). Now each cell stores `1/variance` (8 more bytes, one
   division per update) and the factors are multiplied into a per-class
   product from which a single logarithm is taken (with folding if the product
   leaves `[1e-100, 1e100]`). Cost: NB `learn` is 33 % slower and the cell
   grows from 40 to 48 bytes; in exchange prediction, which is far more
   frequent, is twice as fast. Equivalence test against the term-by-term sum.
2. **A single leaf evaluation for voting and training**
   (`Classifier::test_then_train`): in prequential mode the tree routes the
   instance and computes the NB once, and reuses it for the vote and for the
   adaptive-NB counter. Bit-for-bit identity test against `votes_into` +
   `learn`.
3. **Split candidate evaluation.** Measuring ARF with 10, 5 and 1 candidates
   per attribute (46k, 66k and 107k inst/s) confirmed that split attempts
   dominate ARF (with λ = 6 and `grace_period = 50` there is one attempt every
   ~8 instances per leaf). One `exp` per (candidate, class) was removed —MOA's
   split `lt+eq`, `gt` is algebraically equivalent to `cdf·w`, `w − cdf·w`—
   and the prior entropy is computed once per attempt. The rest are exact
   `log2` (entropy) and `erfc` (CDF); they have not been replaced by
   approximations so as not to alter the decisions.
4. **Per-tree, block-wise execution** (section 2): improves locality on one
   thread and avoids synchronizing threads at every instance.

No `unsafe` is used: no measurement justified it.

## 6. Python API

* PyO3 0.30 (`Bound`, `PyClassInitializer`, `Python::detach`) and rust‑numpy
  0.30; `abi3` wheel built with maturin.
* `X` must be a `float64`, 2‑D, C‑contiguous `ndarray`; `y` a 1‑D integer
  array (`uint32` is used without copying, other integer types are converted
  with a range check). Dtype, dimensions, contiguity, shapes, labels,
  categories and weights are validated on every call with explicit messages;
  no silent copies of `X` are made.
* Buffers are taken with rust‑numpy's read-only *borrow guards* and held for
  the whole call, including the stretch with the GIL released.
* No Python object per sample inside the loops.

## 7. Model persistence

* `serde` + [postcard](https://docs.rs/postcard) (compact binary). All models
  implement the `Persist` trait (`to_bytes`, `from_bytes`, `save`, `load`);
  the complete state is saved (configuration, statistics, random generators,
  detectors and background trees), so a restored model continues the stream
  **bit for bit** like the original (test `tests/persist.rs`).
* Header: magic number, format version, type name (`hoeffding_tree`,
  `ozabag<naive_bayes>`…) and FNV‑1a checksum of the contents. Loading a file
  of another type, of another version, truncated or corrupt gives an explicit
  error.
* The checksum detects accidental corruption, not tampering: only trusted
  files should be loaded (a tampered file can cause a later `panic`, never
  undefined behavior).
* Vote buffers and the thread *pool* are not saved (it is rebuilt with the
  same number of threads). Custom drift detectors are not serializable and
  `to_bytes` reports this with an error.
* Python: `model.save(path)` / `fugaxml.load(path)`, `to_bytes` /
  `from_bytes`, and support for `pickle` and `copy.deepcopy`. Classifiers of
  the CapyMOA-style layer are saved with pickle (schema + parameters + native
  model).
* The format version must be incremented on any change to a persisted struct;
  there is no migration between versions.

## 8. CapyMOA compatibility layer

Pure Python package (`python/fugaxml/`) on top of the native module
`fugaxml._core`: `stream`, `core`, `classifier`, `evaluation`,
`evaluation.visualization`, `drift.detectors`, with CapyMOA 0.15's names,
signatures and default values.

* **Metrics**: the formulas of MOA's
  `BasicClassificationPerformanceEvaluator` and
  `WindowClassificationPerformanceEvaluator` are replicated, including their
  quirks: kappa M uses as reference the majority class *including the current
  instance*; temporal kappa assumes class 0 before the first instance;
  undefined precision/recall count as 0 and the macro averages run over all
  classes; `f1_score`, `precision` and `recall` without suffix are the micro
  versions (= accuracy); the windowed evaluator uses a sliding window (also
  for the majority class) recorded every `window_size` instances and appends
  the final partial window; its `instances` column counts all instances seen.
  The tests compare the values against real CapyMOA with tolerance 1e‑9.
* **Fast evaluation**: with a fugaxml classifier and stream,
  `prequential_evaluation` makes a single call to the Rust evaluator, which
  returns snapshots of the cumulative and windowed metrics every
  `window_size` instances. The slow path (Python loop) gives exactly the same
  metrics (test).
* **Deliberate differences**:
  * Classification only, and only the algorithms listed in §10.
  * Streams are loaded fully into memory (no lazy reading or MOA generators);
    `get_moa_stream()` returns `None`.
  * MOA CLI strings, `minibatch_size`, `remove_poor_attrs` and numeric
    observers other than the Gaussian one are not supported
    (`NotImplementedError`).
  * `predict` returns `None` when the model does not vote (like CapyMOA), but
    on the fast path the stored predictions use 0 in that case; the score is
    identical (CapyMOA also scores `None` as class 0).
  * `roc_auc` is computed from the hard predictions (same as CapyMOA's
    evaluator when used instance by instance; its optimized Java loop uses the
    votes).
  * A non-existent metric name raises `AttributeError` (CapyMOA returns
    `None`).
  * `ADWIN` only signals increases of the mean, like MOA's
    `ADWINChangeDetector` that CapyMOA wraps (same detection indices in the
    tests).
  * NB vs CapyMOA: same predictions except in the first instances with zero
    likelihood for every class (2 of 6000 in the comparison test).
* **CSV**: a column is numeric if all its non-missing values are numbers;
  otherwise nominal. Categories and class labels are indexed in alphabetical
  order. Options: `class_index`, columns forced to nominal, delimiter.

## 9. Known limitations

* Classification only.
* `OzaBag` from Python accepts `hoeffding_tree` or `naive_bayes` as base
  learner (in Rust it is generic over any `Classifier + Clone`).
* Ensemble parallelism lives in the block operations; sample-by-sample
  `learn` is sequential on purpose (distributing per instance costs more than
  it saves).
* The memory attributed to the model (`model_bytes`) is our own accounting
  (vector capacities and struct sizes), not an allocator measurement.
* Wheels: built and tested on Linux x86‑64; macOS wheels are produced by
  cross-compilation and Windows wheels only in CI, untested on this machine.
  Not published on PyPI.

## 10. Coverage against CapyMOA and later algorithm batches

This section records, block by block, the algorithms added after the initial
core (§1–§9): status against CapyMOA, the decisions taken and the measured
equivalence with CapyMOA.

### 10.1 Status against CapyMOA 0.15.1

Status against CapyMOA 0.15.1 (what each module exports):

| CapyMOA module | Done | Pending |
|---|---|---|
| `classifier` (27) | NaiveBayes, HoeffdingTree, OnlineBagging, AdaptiveRandomForestClassifier, MajorityClass, NoChange, KNN, OnlineAdwinBagging, LeveragingBagging, OzaBoost, DynamicWeightedMajority, OnlineSmoothBoost, StreamingRandomPatches, SGDClassifier, PassiveAggressiveClassifier, EFDT, HoeffdingAdaptiveTree | WeightedkNN, SAMkNN, StreamingGradientBoostedTrees, StochasticGradientTree, ShrubsClassifier, LAST, PLASTIC, CSMOTE, DynamicEnsembleMemberSelection, Finetune |
| `drift.detectors` | ADWIN, DDM, EDDM, RDDM, PageHinkley, CUSUM, HDDMAverage, HDDMWeighted, GeometricMovingAverage, EWMAChart, STEPD, SEED, OPTWIN, STUDD, KolmogorovSmirnov, CramerVonMises, AndersonDarling, ChiSquare, PSI, KLDivergence, JensenShannon, Hellinger, Wasserstein, EnergyDistance, MMD, BNDM, D3 | ABCD (PyTorch) |
| `regressor` (15) | TargetMean, FadingTargetMean, NoChange, KNNRegressor, SGDRegressor, PassiveAggressiveRegressor, FIMTDD, ORTO, ARFFIMTDD, AdaptiveRandomForestRegressor | SOKNL, SOKNLBT, StochasticGradientTree, StreamingGradientBoostedRegression, ShrubsRegressor |
| `anomaly` (10) | HalfSpaceTrees, OnlineIsolationForest, StreamingIsolationForest, RSHash, Loda, RobustRandomCutForest, StreamRHF, IForestASD, AdaptiveIsolationForest | Autoencoder (PyTorch) |
| `cluster` (4) | Clustream, Clustream_with_kmeans, ClusTree, Denstream_with_dbscan | – |
| `ssl`, `automl`, `ocl` | – | all |

### 10.2 Second batch: ensembles, detectors, linear models, trees, regression and anomaly detection

Decisions of the second batch:

* **Detectors** (`detectors.rs`). Written from the description of the
  algorithms and validated as a black box: on the same error streams they give
  **exactly the same detection positions** as CapyMOA's
  (`test_detectors_give_capymoa_detections`). After signalling a change they
  reset at the next value, as in MOA.
* **`AdwinBagging`** covers OzaBagAdwin (Poisson(1)) and Leveraging Bagging
  (Poisson(6), without output codes). Each member's error is measured *after*
  training it on the instance, as in MOA. It is sequential: a detection in any
  member resets the worst one, so members are not independent within a block
  and it cannot be parallelized like `OzaBag` without changing the result.
* **`OzaBoost`**: same weighting scheme as MOA; a member votes with
  `ln((1-e)/e)` and does not vote if its error is 0 or greater than 0.5.
* **`Knn`**: Euclidean distance with each numeric attribute scaled by its
  range in the window (plus the query), nominals 0/1 and missing values with
  the maximum difference. On numeric data it matches CapyMOA on
  99.97–100 % of the predictions; with nominals and missing values (`mixed`)
  it matches on 96.6 % (and is slightly more accurate: 0.757 vs 0.750).
* **Measured equivalence** (20,000 instances, means of 5 seeds, accuracy
  fugaxml / CapyMOA): OzaBagAdwin 0.887/0.885 (Electricity),
  0.905/0.891 (`mixed`), 0.868/0.874 (`rbf20`); Leveraging Bagging
  0.916/0.914, 0.914/0.905, 0.936/0.937; OzaBoost 0.898/0.893, 0.896/0.882,
  0.896/0.906. The negative differences are within one or two standard
  deviations across seeds (up to 0.010); the advantage on `mixed` comes from
  the tree's handling of missing values (item 7 of §3).
* **`DynamicWeightedMajority`** (Naive Bayes experts by default, as in MOA):
  deterministic; matches CapyMOA on 99.92–100 % of the predictions on four
  datasets (the few differences come from Naive Bayes in the first instances,
  item 2 of §3).
* **`OnlineSmoothBoost`**: deterministic given the base tree. With trees in
  MOA mode it matches CapyMOA on 98.8–99.6 %; with fugaxml's default trees,
  94.8–99.5 % and equal or higher accuracy on three of four datasets
  (0.8736/0.8715, 0.8985/0.8803, 0.8710/0.8703, 0.8730/0.8740).
* **Control-chart detectors** (`GeometricMovingAverage`, `EwmaChart`,
  `Stepd`): same detections as CapyMOA on the six streams tested. Two usage
  warnings, which also apply to MOA: with its default `lambda = 1` the
  geometric moving average can never fire on 0/1 errors, and the EWMA chart
  gives many false alarms (171 on 20 stationary streams of 3000 values).
* **`StreamingRandomPatches`** is the ARF forest with one attribute subspace
  per tree instead of per leaf (`subspace_per_tree`) and ADWIN with delta
  1e‑5 / 1e‑4. When the attribute combinations can be enumerated (up to
  5000), they are shuffled and dealt round-robin to the trees, as MOA does:
  with an independent draw per tree the informative subsets can end up
  under-represented (measured on `sea`, 3 attributes: 0.8705 with random
  draws, 0.8867 with round-robin dealing; CapyMOA 0.8855). Accuracy
  fugaxml / CapyMOA with 30 trees and 20,000 instances (means of 5 and 3
  seeds): Electricity 0.9150/0.9129, `mixed` 0.9177/0.9140, `rbf20`
  0.9854/0.9849, `sea` 0.8867/0.8855. As in ARF, the error for the detector
  is measured after training the tree on the instance.
* **`LinearClassifier`** (`SGDClassifier`, `PassiveAggressiveClassifier`).
  CapyMOA wraps scikit‑learn's `SGDClassifier.partial_fit`; here it is the
  same update rule in Rust (classification losses, L2 or no penalty,
  `optimal`, `constant`, `invscaling` learning rates, PA‑I and PA‑II,
  one-vs-rest). The weights are stored divided by a scale factor, as in
  scikit‑learn. On 20,000 instances of four datasets: identical predictions
  and weights equal up to 1e‑14 in every variant except the logistic loss.
  With `log_loss` the formulas are the same (both are bit-for-bit identical
  for about 500 instances), but afterwards they diverge numerically: identical
  on Electricity and Covertype, 91–97 % identical predictions and accuracy
  within 0.002 on `sea` and `rbf20`. I have not found the origin of that first
  rounding difference. Not included: regression losses, L1/elastic net
  penalty, `class_weight` or averaging. In time, the difference is very large
  because CapyMOA calls scikit‑learn instance by instance: 12–45 s vs
  1–15 ms on those 20,000 instances.
* **`Efdt`** (EFDT / Hoeffding Anytime Tree). Tree with linked nodes (not the
  Hoeffding Tree's arena) in which split nodes also keep statistics. A leaf
  splits when the mean merit of its best attribute exceeds the Hoeffding bound
  against not splitting, or when the bound drops below the tie threshold;
  every `min_samples_reevaluate` instances the split nodes are re-evaluated
  and replaced if another attribute is better. It is not identical to MOA's (I
  do not have its exact details): on six datasets, accuracy fugaxml /
  CapyMOA 0.8330/0.8226 (Electricity), 0.8932/0.8856 (Covertype 100k),
  0.6543/0.6536 (Airlines 50k), 0.9363/0.9346 (`rbf20`), 0.9085/0.9085
  (`mixed`), 0.8696/0.8700 (`sea`); prediction agreement 91.4–99.96 %; the
  trees differ in size (e.g. 89 nodes vs 165 on Electricity, 193 vs 113 on
  `sea`). No memory management or pruning to a leaf.
* **`HoeffdingAdaptiveTree`**. ADWIN at every node on the prediction error;
  an alternate subtree when an increase in error is detected; replacement or
  discarding with MOA's bound when both exceed 300 instances. The Poisson(1)
  weight is applied only at the leaves: applying it at every level (first
  version) inflated the weights and gave 0.850 on `sea` vs CapyMOA's 0.879.
  Mean accuracy over 5 seeds / CapyMOA (whose result does not change with the
  seed): 0.8446/0.8391 (Electricity), 0.8795/0.8754 (Covertype 100k),
  0.6518/0.6460 (Airlines 50k), 0.9053/0.9075 (`rbf20`), 0.9048/0.8821
  (`mixed`), 0.8780/0.8790 (`sea`); deviation across seeds up to 0.003. The
  trees are considerably smaller than MOA's on Electricity and Covertype
  (about 20 nodes vs 187 and 232); I have not found out why. No memory
  management.
* **Regression** (`regression.rs`, `fugaxml.regressor`). `Regressor`
  interface (`f64` target), schema without classes (`Schema::regression`),
  streams with `target_type="numeric"` and `prequential_evaluation` for
  regression. The six regressors implemented give **the same predictions as
  CapyMOA up to 1e‑9** in the 12 configurations tested, and the cumulative and
  windowed metrics are equal up to 1e‑9 (`test_regressors_match_capymoa`). MOA
  details that had to be reproduced and that are not the usual ones:
  * `rmae`, `rrmse` and `r2` compare against the **mean of the targets seen
    before each instance** (a prequential mean predictor), not against the
    mean of the whole stream;
  * the adjusted R² counts the target among the attributes (`p = n_features +
    1`) and, in the windowed evaluator, uses the total number of instances,
    not that of the window;
  * in the windowed evaluator, while the window is not full the mean is
    divided by the number of instances including the incoming one.
* **kNN** (classification and regression): MOA scales each attribute by its
  range in the window, without including the queried instance. With that, the
  regression kNN is identical to CapyMOA's and the classification kNN goes
  from 99.97 % to 100 % identical predictions on numeric data (96.6 % on
  `mixed`, with nominals and missing values).
* **`Rddm`**: same detections and same warnings as CapyMOA on 10 streams (up
  to 160,000 values) with two configurations. A detail that is not in the
  description of the algorithm and that was hard to find: when the concept
  exceeds `max_size_concept` and the statistics are rebuilt from the latest
  predictions, MOA **keeps the previous minima**, so right after that rebuild
  the detector is very sensitive and usually signals a change within a few
  values.
* **Anomaly detection** (`anomaly.rs`, `fugaxml.anomaly`).
  `AnomalyDetector` interface (`learn`, `score`), AUC and
  `prequential_evaluation_anomaly`. The AUC matches CapyMOA's up to 1e‑12 for
  the same scores; the other columns of its evaluator (s_auc, Accuracy, Kappa,
  G‑Mean...) are not included.
* **`HalfSpaceTrees` and two defects in MOA.** Inspecting by reflection the
  trees built by `moa.classifiers.oneclass.HSTrees` shows that:
  1. **it counts the class attribute as one more dimension** (with 2
     attributes it uses `dimensions = 3` and nodes splitting on attribute 2,
     the label, appear): when scoring an instance it can use its true label;
  2. when building a tree it does not restore the lower bound of the work
     space after the right subtree, so the bound propagates to everything
     built afterwards and the trees partition the data much less.
  Here the detector follows the paper and never sees the label. It gives AUC
  0.972 / 0.971 / 0.945 on three synthetic datasets vs 0.982 / 0.966 / 0.979
  for CapyMOA: that is, up to 0.034 less than a figure that in CapyMOA is
  inflated by using the label. Depths are counted as in MOA (root = 1).
* **`WeightedkNN` is not done.** A kNN with votes weighted by 1/distance
  (`Knn::weighted`) only matches CapyMOA's on 72–99 % of the predictions
  depending on the dataset, so it is not offered under that name until we
  understand how it differs.
* **License.** The project is distributed under **GPL‑3.0‑or‑later**
  (`LICENSE`), the same family as MOA (GPL‑3), because several parts (ADWIN,
  the Hoeffding Tree, ARF) closely follow its implementation. The modules
  ported from CapyMOA (BSD‑3) and the Robust Random Cut Forest (derived from
  the `rrcf` package, MIT) keep their notices in `THIRD_PARTY_NOTICES`; both
  licenses are compatible with GPL‑3.

### 10.3 Drift detectors: SEED, OPTWIN, STUDD and data drift detectors

* **`Seed`** (`seed.rs`). Written from the paper (Huang et al. 2014) and validated
  against MOA as a black box. What the paper does not pin down and had to be found out by
  reflection: the variance increment uses a mean that already includes the new value;
  the variance of a block is the sum of the window's increments while it was the most
  recent block (merging or dropping blocks adds or subtracts those amounts);
  compression runs when a new block is opened if more than `compress_term` blocks have
  been opened since the previous compression and the window has at least two blocks; the
  tolerance for merging the k-th pair counting from the most recent one is
  `epsilon_prime · alpha · k`. Same detection positions as CapyMOA in 72
  combinations (12 streams of up to 166,770 values, with abrupt and gradual changes,
  real values and a stationary stream of 160,000, times 6 configurations). MOA only
  accepts `block_size` 32–256, `epsilon_prime` 0.0025–0.01, `alpha` 0.2–0.8 and
  `compress_term` 50–100; outside those ranges there is nothing to compare against. Time on
  501,251 values: 0.33 s vs 2.51 s.
* **`Optwin`** (`optwin.rs`), port of CapyMOA's Python code (BSD‑3) with our own t and F
  quantiles (`stats.rs`). The precomputed tables match: identical cuts in 7
  configurations (501–3001 window lengths) and thresholds within 2.1e‑12
  relative; they are built in 1.95 s vs 6.6 s. Two deliberate differences:
  1. **CapyMOA defect with a full window.** Its circular list writes the new value
     over the oldest one before reading it, so the sums subtract the value that has
     just entered and move the wrong element between subwindows; from then on its
     statistics do not describe the window (measured: historical sum 117 with 101 actual
     after 3000 values). Here the sums are correct; until the window fills up for the
     first time the detections match CapyMOA's. Effect measured on 20 streams
     (600,379 values, 78 error increases): changes found within 500 values, 62 with the
     correct sums vs 29 with the defect; detections outside that band, 51 vs 14; median
     delay 55 vs 70. In the test (`test_optwin_tables_match_and_detection_against_capymoa`,
     10 streams, 22 increases ≥ 0.1, band of 1000): default configuration, 19 increases
     detected vs 6 and 149 detections outside the band vs 14. **Trade-off:** on
     stationary streams with a low error rate CapyMOA gives fewer false alarms, because
     with a full window it stops detecting (Bernoulli streams of 40,000 values, rate
     0.05 / 0.1: 116 / 19 vs 45 / 14).
  2. **Optimal cut.** The largest root of the test equation is taken, found by
     bracketing. CapyMOA's `fsolve` starts from `(L − 30)/L` and gives that same root when
     `w_length_min ≥ 30`; with `w_length_min = 10` it lands on the smaller root or does not
     converge (14 of 301 cuts differ).
  `empty_w=False` raises `NotImplementedError` (CapyMOA accepts and ignores it).
* **`STUDD`**: Python wrapper (student + detector). Agreement signal, detections and
  warnings identical to CapyMOA in 72 of 72 runs with the same student (a test
  classifier in Python and Naive Bayes). With Hoeffding Tree as the student, 0 of 36: the
  two trees are not identical (the signal matches on 99.4–99.8 % of the elements).
* **Data drift detectors** (`fugaxml.drift.detectors`, implemented in
  `drift/data_drift.py`): same interface as CapyMOA (`fit`, `auto_fit_samples`,
  `add_element`, `compare`, `DataDriftResult`, Bonferroni correction). No SciPy:
  KS, Cramér‑von Mises, Anderson‑Darling, chi-squared, Wasserstein and energy distance
  are computed in Rust (`stats.rs`); PSI, KL, Jensen‑Shannon, Hellinger, MMD and BNDM
  with NumPy only; D3 uses scikit‑learn like CapyMOA's (lazy import, not a
  dependency). Comparing every result at every step (6,592–9,968 per detector):
  statistic within 1.2e‑12 and p-value within 8.7e‑13 in absolute value, and **all**
  decisions (global and per attribute) and detection positions equal. Against SciPy
  directly, the exact KS p-values are bit-for-bit identical with samples of the same
  size and differ by at most 3.6e‑13 relative with different sizes, including p-values
  of 1e‑72. Times: KS 2.0 s vs 23.3 s, BNDM 8.9 s vs 139 s, Anderson‑Darling 0.43 s vs
  2.69 s; the histogram-based ones take the same time. In MMD the statistic is identical
  and the p-value is a permutation estimate that CapyMOA does not seed (over 4944
  results: mean difference 0.00015, maximum 0.228, 98.3 % identical decisions);
  `seed=` makes it reproducible. The two-sided asymptotic KS p-value (samples of more
  than 10,000 observations) is not included: `NotImplementedError`.
* **`ABCD` is not done**: its encoder is a PyTorch model.

### 10.4 Remaining anomaly detectors

* **Remaining anomaly detectors** (`oifor.rs`, `iforest.rs`, `rshash.rs`, `loda.rs`, `rrcf.rs`,
  `rhf.rs`; native class `fugaxml.AnomalyDetector(kind, ...)` and wrappers in `fugaxml.anomaly`).
  The eight missing from `capymoa.anomaly` are in: `OnlineIsolationForest`, `StreamingIsolationForest`,
  `RSHash`, `Loda`, `RobustRandomCutForest`, `StreamRHF`, `IForestASD` and `AdaptiveIsolationForest` (only
  `Autoencoder`, which requires PyTorch, is missing). None of them wraps MOA: they are CapyMOA's own Python
  code (BSD‑3) and have been ported faithfully. `prequential_evaluation_anomaly` has not changed: its fast path
  already worked for any native object with `score_then_learn`.
* **Label.** Running each CapyMOA detector twice on the same attributes, with the true
  labels and with shifted labels, the eight give identical scores: they do not use the
  label. Only `HalfSpaceTrees` (MOA) changes (maximum difference 0.20), as was already known. Ours
  never see it and there is a test that checks this.
* **Comparison with CapyMOA.** They are randomized algorithms and the random numbers cannot be
  shared, so means over 5 seeds are compared on 4 streams of 4000 instances with 5 %
  outliers (`three`, `wide`, `mix8` with 8 attributes and CapyMOA's `TinyBlobs`), with the same parameters
  (CapyMOA's defaults, except `RobustRandomCutForest(tree_size=256, n_trees=40)` and
  `IForestASD(window_size=512)`). AUC after the first 1024 instances, CapyMOA / ours, on
  `three`, `wide`, `mix8`, `blobs`:
  `OnlineIsolationForest` 0.933/0.928, 0.948/0.950, 0.985/0.988, 0.953/0.941;
  `StreamingIsolationForest` 0.9971/0.9972, 0.9722/0.9721, 0.9998/0.9999, 0.9955/0.9959;
  `RSHash` 0.9986/0.9985, 0.9757/0.9756, 1.0000/1.0000, 0.9980/0.9982;
  `Loda` 0.9976/0.9977, 0.9738/0.9747, 0.9994/0.9994, 0.9949/0.9963;
  `RobustRandomCutForest` 0.9975/0.9976, 0.9617/0.9631, 0.9993/0.9992, 0.9947/0.9950;
  `IForestASD` 0.9968/0.9969, 0.9713/0.9712, 0.9997/0.9997, 0.9952/0.9952;
  `AdaptiveIsolationForest` 0.9972/0.9972, 0.9705/0.9709, 0.9998/0.9999, 0.9958/0.9941;
  `StreamRHF` 0.826/0.815, 0.927/0.920, 0.920/0.923, 0.892/0.887. All differences are below one standard
  deviation across seeds (the largest, −0.012, is 0.6 deviations). The scale of the scores (5th/50th/95th
  percentiles of inliers and outliers) matches for all of them; for example `RobustRandomCutForest` on `three`: inliers
  2.58/4.32/11.80 vs 2.57/4.37/12.02. Moreover, with the same data and 5 seeds per side, the
  instance-by-instance correlation of the mean score is 0.971–0.999, the same (±0.004) as that of
  our implementation with itself using another 5 seeds. With very small ensembles (5 trees,
  250 instances, test `test_detector_against_capymoa`) `StreamRHF` falls below CapyMOA:
  AUC 0.823 vs 0.878 with 3 seeds, 0.806 vs 0.847 with 10 (standard deviation of the per-seed
  difference 0.10); with 25 trees and 600 instances it is better (0.896 vs 0.889).
* **Speed** (an informal measurement, 4000 instances; CapyMOA measured with the machine under load):
  `OnlineIsolationForest` 150 s vs 0.04 s; `StreamingIsolationForest` 121 s / 0.51 s; `RSHash`
  37 s / 0.34 s; `Loda` 12 s / 0.16 s; `RobustRandomCutForest` 143 s / 0.42 s; `StreamRHF` 893 s / 1.9 s;
  `IForestASD` 5.6 s / 0.04 s; `AdaptiveIsolationForest` 4.8 s / 0.03 s.
* **Deliberate differences from CapyMOA.**
  1. `RobustRandomCutForest`: CapyMOA scores by inserting the instance into each tree and deleting it afterwards,
     which advances its random generator (scoring alters later results). Here the
     displacement the insertion would cause is computed without touching the tree; scoring twice gives the same result.
  2. `StreamRHF`: CapyMOA has two defects that are not reproduced here. On insertion it recomputes the kurtosis using only the incoming instance (internal
     nodes do not store data), so the "new" split attribute is always the last one and almost
     every insertion rebuilds the tree from the first node that does not split on it; and the instance that
     completes a window is inserted twice. By default we use the kurtosis of the node's data plus
     the instance, which is what CapyMOA's code intends (it could not be checked against the paper).
     Measured effect: the median inlier score rises by about 0.03 (0.810 vs 0.782 on `three`) and the AUC
     changes by between −0.011 and +0.003.
     In addition, its `predict` is inverted (it returns 0 when the score exceeds 0.5); ours
     returns 1.
  3. `IForestASD`: CapyMOA reseeds the generator with the same seed at every rebuild
     (all windows sample the same positions); here each rebuild uses fresh numbers.
     As in CapyMOA, there is no change detection: the forest is rebuilt at every window.
  4. `RSHash`: CapyMOA uses Python's `hash()`, which is salted per process, so its scores
     change from one run to the next with the same seed; here the hash function is fixed. With the
     default parameters it takes 48 MB, as in CapyMOA.
  5. `seed=None` is equivalent to seed 1 (in CapyMOA, `StreamingIsolationForest` and `IForestASD` are not
     reproducible without a seed). `OnlineIsolationForest(n_jobs != 1)` raises `NotImplementedError`.
  6. Missing values: the native class rejects non-finite values with `ValueError`; these algorithms do not
     define what to do with them.
* In the coverage table (§10.1), the `anomaly` row becomes: implemented `HalfSpaceTrees`,
  `AdaptiveIsolationForest`, `IForestASD`, `Loda`, `OnlineIsolationForest`, `RSHash`,
  `RobustRandomCutForest`, `StreamRHF`, `StreamingIsolationForest`; `Autoencoder` is missing.

### 10.5 Regression trees: FIMT-DD, ORTO, ARFFIMTDD and Adaptive Random Forest for regression

* **What is there.** `fimtdd.rs` (`Fimtdd`, `Orto`, `ArfFimtdd`) and `arf_reg.rs`
  (`AdaptiveRandomForestRegressor`); in Python, `FIMTDD`, `ORTO`, `ARFFIMTDD` and
  `AdaptiveRandomForestRegressor` with CapyMOA's signatures. A single tree serves
  all three: ORTO adds option nodes and ARFFIMTDD adds leaves that predict the
  mean and observe a random subspace of attributes. SOKNL has not been done.
* **How the rules were found out.** Without reading MOA's code: reflection with
  JPype on the live object, direct calls to the E-BST observer and to the criterion
  with hand-made data, and state dumps compared node by node. That is how, among
  others, the following came out: the criterion is *variance* reduction (not standard
  deviation reduction) and is 0 if either side weighs less than 5; with a single
  candidate attribute the node always splits; children inherit the perceptron weights
  but reset the learning rate; the E-BST "bad splits" pruning does nothing in MOA; the
  rule that discards the alternate tree when the mean of Q drops never fires.
* **MOA defects fixed.** CapyMOA (MOA) has real defects that are not reproduced
  here: (1) the leaf accumulates the normalized absolute error as if it were a
  target value, subtracting the mean from it; (2) a new leaf of a regression tree
  predicts 0 until it sees an example; (3) the E-BST ignores the instance weight;
  (4) a promoted alternate subtree is left without a pointer to its parent and MOA
  takes it for the root: when its leaf splits, or when its own alternate wins, the
  new subtree replaces the **whole tree**; (5) in the forest, the ADWIN detectors
  receive the tree's prediction instead of its error, and since they only react to
  increases, the forest adapts if the mean of the target rises but not if it falls;
  (6) all trees in the forest start from the same seed.
* **Equal to or better than CapyMOA in the tests** (`test_trees_equal_or_better_than_capymoa`,
  cumulative RMSE, 9000 instances): FIMTDD is identical on the streams without change
  alarms and better with alarms (e.g. 11.30 vs 3.99 on recurring concepts with
  aggressive parameters); ARFFIMTDD, between 0.36 and 0.995 times CapyMOA's RMSE.
  Forest of 10 trees, mean of 2 seeds (`test_forest_equal_or_better_than_capymoa`):
  between 0.36 and 0.87 times.
* **Effect of the fixes (default values vs CapyMOA).** Forest of 100 trees, mean
  RMSE over 5 seeds: linear 0.731 vs 1.773; non-linear 2.704 vs 3.384; abrupt change
  with the mean falling 3.025 vs 4.504 (MOA replaces between 3 and 11 trees out of
  100; we replace all 100); recurring concepts 2.879 vs 7.941; target shifted by
  +1000, 11.35 vs 56.86. In the standalone FIMTDD tree the difference is small (7.265
  vs 7.273 with abrupt change; 15.63 vs 16.71 with the shifted target) and zero on
  four of the seven streams. Standalone ARFFIMTDD improves on six streams (6.67 vs
  11.75 with abrupt change) and is 1.3 % worse on one (4.525 vs 4.466). How much each
  fix contributes separately has not been measured.
* **ORTO is not compared with MOA.** MOA's ORTO returns exactly 0 for every instance
  that reaches an option node (98 % of the predictions on one stream) and its R² is
  negative on the seven streams tested, even when it creates no option at all. Ours
  follows the paper (Ikonomovska et al., ICML 2011): when the Hoeffding bound does not
  separate the best attribute, options are created with the attributes whose merit
  ratio is ≥ 1 − ε, at most `floor(candidates · decay^level)` and without exceeding
  `max_trees`. That rule is our reading of the paper. Result: compared with our
  FIMTDD it improves on one stream (4.58 vs 4.65), ties on three and is worse on
  three (1.31 vs 1.21 on the linear one).
* **Limits.** FIMTDD with instance weights other than 1 does not match MOA (its
  perceptron weights differently; this is not reachable from CapyMOA). Nominal
  attributes are ignored, as in MOA. Missing values are accepted (MOA throws an
  exception). The forest is sequential: 1.3–2.0 s vs CapyMOA's 3.7–8.7 s per
  10,000 instances with 100 trees.

### 10.6 Stream clustering: CluStream, DenStream and ClusTree

* **What is there.** `Clusterer` trait (`cluster.rs`: learn one instance; micro- and macro-clusters as centers, radii and weights) and three algorithms implemented from the papers, without translating MOA: CluStream with offline k-means (Aggarwal et al. 2003), DenStream with offline DBSCAN (Cao et al. 2006) and ClusTree (Kranen et al. 2011). Native class `fugaxml.Clusterer(kind, n_features, **params)` with `learn_snapshots(X, every)` that learns the block in Rust; `fugaxml.cluster` layer with CapyMOA's four classes (same names, signatures and default values) and `ClusteringEvaluator` in `fugaxml.evaluation` (like CapyMOA's, it stores snapshots and computes no metrics).
* **CapyMOA uses the label as an attribute.** `MOAClusterer.train` passes the instance with its class to MOA and MOA treats it as one more coordinate (CapyMOA removes it from the centers afterwards). Measured: with the same attributes and different labels the micro-clusters of all four algorithms change and DenStream's DBSCAN separates the clusters by label. Ours only see the attributes. For the comparison, CapyMOA is given a constant label; there is no compatibility option. CapyMOA is deterministic and its seed has no effect (no wrapper accepts it and `setRandomSeed` is commented out).
* **Protocol.** CapyMOA provides no metrics, so the same ones are computed for both from the clusters they expose: every 1000 instances, the last 1000 points are assigned to the nearest center and SSQ, purity, ARI (labels are only used here) and number of clusters are measured. For the algorithms that only have micro-clusters, the same scikit-learn k-means is added on top of each library's micro-clusters (row `+km`), because the purity and ARI of hundreds of micro-clusters mostly measure how many there are. 3 synthetic families × 5 streams of 20,000 points, electricity and covtype (20,000 rows); 5 seeds for the k-means.
* **Results (ours vs CapyMOA).** *Clustream_with_kmeans*: equal or better on everything; ARI 1.000 vs 0.859 (blobs), 1.000 vs 0.710 (10 % noise), 0.927 vs 0.836 (moving clusters); covtype SSQ 2.996e5 vs 3.329e5; electricity equal. *Clustream* (micro): equal (SSQ within ±1 %); with `+km`, equal or better except the covtype ARI (0.130 vs 0.139). *ClusTree*: more micro-clusters (758 vs 487 on blobs), hence better SSQ and purity but lower micro-cluster ARI; with `+km`, equal or better on everything. *Denstream_with_dbscan*: mixed; better SSQ and purity on electricity (0.027 vs 0.524; 0.798 vs 0.670) and better ARI with noise (0.919 vs 0.812); worse ARI with moving clusters (0.950 vs 0.966) and more clusters than the real ones on electricity (117 vs 28, real 2); on covtype neither finds clusters with ε = 0.02 on the unnormalized attributes.
* **Measured decisions.** CluStream: the boundary is t × the RMS deviation taken over the N·d per-coordinate deviations; the other reading (RMS distance, √d larger) gave worse SSQ on 4 of 5 streams. m = `max_num_kernels` (the paper gives no value). Offline k-means: k-means++ with 10 restarts, seed `random_seed` (extra parameter). DenStream: time n/speed; T_p from the paper if βμ > 1 and otherwise 1 unit; DBSCAN core = neighborhood weight ≥ μ (requiring the point's own weight, as the paper says, gave more spurious clusters: ARI 0.946 vs 0.950 with movement and 0.893 vs 0.919 with noise). `horizon` is not used (nor in MOA, measured). ClusTree: fan-out 3; λ = log2(20)/horizon (weight 0.05 after `horizon` instances); obsolete entries are reused and not returned; no *anytime* buffers; `breadth_first_strategy=True` raises `NotImplementedError`.
* **Speed** (one measurement, 20,000 2-D points): CluStream 0.14 s vs 2.69 s; ClusTree 0.02 s vs 0.41 s; DenStream 0.007 s vs 1.99 s.
* **Limits.** No pyramidal time frame in CluStream and no *anytime* part in ClusTree; missing values are not accepted; nominal attributes are used as an index (as in MOA).

### 10.7 Synthetic generators and drifting streams (`fugaxml.stream.generator`, `fugaxml.stream.drift`)

- **Generators.** CapyMOA's 14 generators (SEA, Agrawal, classification and regression
  HyperPlane, LED ± drift, Waveform ± drift, RandomRBF ± drift, RandomTree, STAGGER,
  Sine, Mixed) are in Rust (`generators.rs`), implemented from their papers. The Python
  classes have CapyMOA's name, signature and default values. They are infinite streams
  and `_take(n)` generates `n` rows in Rust; that is the fast path of
  `prequential_evaluation`.
- **Conventions.** What the papers do not pin down (attribute names and order, label
  order, which class corresponds to the rule, Waveform labeling, attributes swapped by
  LEDDrift) was observed in CapyMOA as a black box. No MOA code was used.
- **Statistical validation.**
  - Method: 10 seeds, 20,000 rows per seed. The reference for "equivalent" is
    CapyMOA's variation against itself (seed s vs s+100).
  - Identical schema in all 25 configurations.
  - Maximum per-attribute KS equal to the reference (e.g. SEA 0.012 vs 0.011;
    Waveform 0.014 vs 0.013).
  - Accuracy of NaiveBayes and HoeffdingTree (ours and CapyMOA's HT) with no
    significant difference almost everywhere (e.g. SEA HT 87.31 vs 87.41;
    LED 72.51 vs 72.31; RTG 80.85 vs 78.26 with p=0.24).
  - Documented exceptions:
    - Agrawal with perturbation: hvalue differs because of a MOA defect.
    - Hyperplane: differences of ±0.4 points due to MOA's biased weights.
    - RBFDrift: same difficulty, but KS 0.091 vs 0.058.
- **MOA defects that are not copied** (measured):
  - Agrawal clips the perturbed hvalue to 135,000 (88 % of the values with p=0.05) and
    uses 2/3 instead of the paper's 0.67.
  - HyperPlane: the first weight is 0.731 for every seed 1..30 (seeding of
    `java.util.Random`), and `number_of_classes>2` declares classes it never generates
    (here it gives `NotImplementedError`).
  - HyperPlaneRegression's "noise" multiplies the target by the constant
    1+1/Σw. Here a random factor per row is used.
  - The size of Agrawal's perturbation (±p·range) was tuned to MOA's measured
    behavior: F1 agreement 95.16 % vs 95.07 %.
- **Drift.**
  - `DriftStream`, `AbruptDrift`, `GradualDrift`, `Concept` and
    `RecurrentConceptDriftStream` were ported from CapyMOA's BSD-3 Python code.
  - The "sigmoid" ramp is the one from the literature, `1/(1+e^{-4(n-p)/w})`; CapyMOA 0.15.1
    implements a different, steeper one clipped to the window. Effect measured with w=2000:
    0.285 vs 0.149 of instances from the new concept in the 1000 before the
    center. With CapyMOA's ramp passed as a function, the proportions match
    (0.147 vs 0.149).
  - `position` is the number of instances before the drift; CapyMOA switches one
    instance earlier.
  - Routing is decided in advance and vectorized (it does not depend on the data), so
    drifting streams also use the fast path.
  - Abrupt drift: equivalent drop and recovery (Agrawal f1→f2: drop 41.0
    vs 39.9; STAGGER: 59.2 vs 58.6).
- **Speed (informal).** Between 1.7 and 64 M rows/s in blocks, vs CapyMOA's
  0.3-0.5 M rows/s instance by instance.

### 10.8 Gradient trees: StochasticGradientTree, SGBT and SGBR

* **What is there.** `sgt.rs` (`StochasticGradientTree` classifier and `SgtRegressor`) and
  `sgbt.rs` (`StreamingGradientBoostedTrees`, `StreamingGradientBoostedRegression`);
  in Python, CapyMOA's four classes with their signatures and default values. SGBT's
  base learner is given as a MOA command line, as in CapyMOA (FIMTDD, OzaBag of
  FIMTDD or StochasticGradientTree); anything else raises `NotImplementedError`.
* **How the rules were found out.** Without reading MOA's code: reflection with JPype,
  direct calls to the internal methods with hand-made data (`results/probe/`).
* **MOA defects not reproduced in SGT.** (1) A single discretizer shared by all
  attributes (they all use the global minimum and maximum of the warm-up
  instances); here one per attribute. (2) The pooled variance of a split uses n·M
  instead of n·M². (3) It uses the normal distribution; here Student's t. In addition:
  a single logit for two classes (with two outputs: SEA 85.32 vs 86.27), an explicit
  update step when there is no valid split, and the mean loss of each candidate
  corrected for the optimism of fitting δ with the same gradients (airlines 63.10 →
  66.35; covtype 73.38 → 74.81). MOA's re-split rule was not identified; ours replaces
  the subtree if the best split at a level beats it (t-test on the difference, summed
  variances).
* **MOA defect in SGBT.** It trains with the learning rate but predicts Σ f_i without
  it: the class does not change, the probabilities come out exaggerated and in
  regression with lr ≠ 1 the scale is wrong. Here lr·Σ f_i is predicted. As in MOA,
  attribute subsets are dealt Streaming Random Patches-style (all combinations equally
  if they fit; otherwise, distinct combinations) and binary nominals take a single 0/1
  column (two complementary columns always tie in the FIMT-DD test: covtype 68.44 vs
  72.16).
* **Equal to or better than CapyMOA (measured).** SGT classifier, 50,000 rows: better on
  rbf20 (83.70 vs 76.79), sea (86.27/85.89), mixed (89.64/54.02), electricity
  (74.25/68.96) and covtype (74.81/74.04); **worse on airlines (66.35/66.95)** and on the
  first 20,000 rows of covtype (55.07/55.69). SGT regressor, 5 seeds: RMSE
  0.937/1.011 (linear), 4.765/4.773 (Friedman), 5.668/5.846 (abrupt change). Default
  SGBR, 5 seeds: 0.290/0.337, 1.489/1.774, 1.801/2.099. Default SGBT (5 seeds): sea
  86.80/86.57 and electricity 90.01/89.90 with 20,000 rows; with 3000 rows covtype
  76.71/76.40, rbf20 88.09/88.30 and airlines 72.77/72.87 (these two worse within one
  standard deviation). SGBT with 10 iterations and 20,000 rows (10 seeds; sea 30): sea
  86.21/85.86, electricity 88.27/88.02, rbf20 96.93/97.00, covtype 79.18/79.23,
  airlines 66.52/66.70 (the last three worse by less than one standard deviation). On
  `mixed` (missing values) MOA's FIMTDD throws NullPointerException; ours works
  (91.48).
* **Limits.** CapyMOA cannot run the default SGBT on more than ~4500 rows of rbf20 on
  a 7.7 GB machine (the JVM dies from lack of memory); that is why part of the
  comparison uses 3000 rows. Shrubs and `use_squared_loss` have not been done.
  Speed (informal): SGT 5 to 15 times faster; SGBT 3 to 10 times in wall-clock time
  (both parallelize the per-class chains).

### 10.9 SOKNL, SOKNLBT and ShrubsRegressor

* **What is there.**
  * `SOKNLBT` is our `ArfFimtdd`: CapyMOA's SOKNLBT gives exactly the same predictions as its ARFFIMTDD (maximum difference 0.0 on 4 streams of 5000).
  * `soknl.rs` is SOKNL (Sun et al., DMKD 2022): our regression ARF forest. Each leaf stores the centroid of its instances, once per instance and without the Poisson weight.
  * To predict, SOKNL sorts the leaves by Euclidean distance (unnormalized attributes) and averages the k nearest. k is chosen by the lowest cumulative sum of squared errors; on a tie the smallest k wins.
  * `cart.rs` is a batch CART (regression and classification) and `shrubs.rs` is ShrubsRegressor, ported from CapyMOA's Python code (BSD-3). ShrubsClassifier has not been done; the classification CART is already in place.
* **What MOA's SOKNL is like** (black box, with JPype reflection and calls to its private methods with hand-made data):
  * leaves predict the mean;
  * the centroid is unweighted and includes the target;
  * the prediction from k leaves is the mean of the target of their centroids, and an empty leaf contributes 0;
  * the per-k errors use the prediction stored in the last call to `predict`.
* **What we do differently in SOKNL.** We follow the paper:
  * the errors for each k are measured with the prediction made before learning the instance;
  * each leaf contributes its own prediction;
  * an empty leaf goes last and contributes its tree's prediction.
* **CapyMOA wrapper defect.** The default `tree_learner`, `SOKNLBT(grace_period=50, split_confidence=0.01)`, reaches MOA without options, so MOA uses 200 and 1e-7. Our defaults are the documented ones, 50 and 0.01.
* **SOKNL results** (mean RMSE over 5 seeds, 100 trees, same tree parameters):
  * better than CapyMOA on all 8 streams, with ratios from 0.69 (abrupt_up 3.41 vs 4.91; bike 57.5 vs 81.8) to 0.92 (friedman 2.175 vs 2.370);
  * also better with each library's defaults (0.60–0.92), with 200 and 1e-7 on both (0.71–0.91) and with fixed k = 10 (0.69–0.89);
  * against our own regression ARF: better on 3 streams (bike 57.5 vs 67.9), equal on 4 and worse on abrupt_up (+1.3 %). Almost all the advantage over CapyMOA comes from the forest fixes.
  * Speed: about 5–7 times faster (1.2–2.6 s vs 11–17 s per 10,000 rows).
* **SOKNLBT results:** equal on 5 streams and better on 3 (recurring 5.13 vs 6.67).
* **Defects of CapyMOA's ShrubsRegressor:**
  1. the target is stored as `int32`;
  2. the window is considered full one instance too early;
  3. `output` (B,1) − `target` (B,) forms a (B,B) matrix, so the gradient uses the mean target of the window;
  4. `l_tree_reg` fails in regression and `update_leaves` does nothing;
  5. the steps are taken on the target's scale: the weights overflow and CapyMOA throws an exception on abrupt, abrupt_up, recurring and bike (in all 5 seeds).
* **Check of the Shrubs port.** With a single attribute, our port matches CapyMOA's code with defects 1–3 fixed up to 4e-8. With several attributes, ties between splits are broken with different random orders; the means over 5 seeds come out equal or slightly better on all 8 streams.
* **Our own change in Shrubs (scale).** The weights are optimized with the target mapped to [0, 1] using the minimum and maximum seen so far, because the algorithm and its 1/(trees+1) step come from classification. In addition, the CART centers the target at each node; thus an affine change of the target changes nothing (maximum difference 8e-10).
* **Shrubs results:** RMSE 0.39–0.50 times CapyMOA's where CapyMOA works (linear 1.08 vs 2.64; friedman 2.50 vs 5.04; fried 2.49 vs 5.14). On the other 4 streams CapyMOA fails. Fixing only defects 1–3 makes CapyMOA worse (linear 3.98): the gradient with the mean acted as regularization, and what makes the algorithm work is the [0, 1] scale.

### 10.10 Online AutoML (`fugaxml.automl`): SuccessiveHalving, Bandit (epsilon-greedy) and AutoClass

* **What it is.** The three classes of `capymoa.automl` with their API (names,
  constructors, default values, `get_model_info()`, `best_model`,
  `base_classifiers` as classes or instances, JSON files).
  `SuccessiveHalvingClassifier` and `BanditClassifier`/`EpsilonGreedy` are a port of
  CapyMOA's Python code (BSD-3); `AutoClass` is written from the paper (Bahri and
  Georgantas, BigData 2023) and from confStream (Carnein et al., LION 2020): MOA was
  only observed as a black box (JPype reflection).
* **Performance.** All the selection runs in Rust (`automl.rs`): the three selectors
  are core `Classifier`s and go through the fast path of `prequential_evaluation`.
  When it is known which models learn (SH between two rungs, AutoClass between two
  window ends) each candidate walks through the block with its own
  `prequential_block` (one thread per candidate with
  `number_of_jobs`/`numberOfCores`) and the selection logic is replayed row by row:
  the result is bit-for-bit identical to the per-instance API and with any number of
  threads. AutoClass creates configurations with a Python factory called only at the
  end of each window. The candidates are copies of the given models.
* **Exact validation.** CapyMOA's code (its `SuccessiveHalvingClassifier` and its
  `BanditClassifier` with epsilon = 0) run on fugaxml learners gives exactly the
  same predictions and the same state as the Rust port (`test_automl.py`).
* **CapyMOA defects fixed** (no compatibility mode):
  `burn_in` counted *pulls* and not rounds (with 75 arms and 150 the burn-in lasted
  2 instances; measured on Electricity, 5 seeds: 87.32 % with 150 rounds vs 85.56 %
  with 2 rounds and 85.43 % for CapyMOA); the bandit used the global unseeded
  `random`; `create_capymoa_classifier` turned `moa.classifiers.lazy.kNN` into
  SAMkNN, did not find ARF or LeveragingBag and, with MOA option letters, silently
  built the default configuration (now an explicit table and translation of the
  letters); division by zero with single-value integer ranges; `model_performances`
  collapsed all configurations of a class into one entry.
* **AutoClass: rules** (detailed in `automl.rs`). It predicts with the member with
  the most hits in the last window; every `windowSize` instances: prequential
  accuracy over the window, the trial ensemble is incorporated, `newConfigurations`
  children are created (parent chosen in proportion to its accuracy, same algorithm,
  truncated normal centered on the parent with standard deviation
  `sigma·2^-lambda`, restart with `resetProbability`, integers rounded, warm start
  with the window if `keepCurrentModel`); a child replaces a worse unprotected
  member, chosen with probability proportional to 1 - accuracy. Differences from MOA
  observed on live objects: MOA ignores the seed (two identical runs give different
  configurations), ignores `-b`, scores the candidates after training them on the
  same window (label leakage: kNN k = 2 with 0.93-0.97 vs 0.77 prequential) and trains
  the child, a copy of the parent, again on instances already seen. Here:
  prequential-only scoring, seed, `base_classifiers` selects algorithms from the
  JSON. `kNNwithPAWandADWIN` does not exist in fugaxml and is skipped with a
  warning.
* **Measured** (CapyMOA's AutoML notebook reproduced on this machine, same files;
  accuracy %, mean (min-max), wall-clock time of `prequential_evaluation`;
  ours/CapyMOA): Electricity 20k AutoClass 89.35 (89.04-89.73) / 88.27
  (88.06-88.43), 2.0 s / 26.0 s; SH over 75 HT 88.25 / 87.23 (the notebook's
  figure), 0.015 s / 99 s; Bandit 87.32 / 85.43, 0.016 s / 58 s. Electricity 8k with
  14 models: AutoClass 91.50 / 91.54 (equal within the spread), 6.0 s / 74 s; SH
  91.73 / 91.30 (with 5 candidate seeds 91.46 / 91.50); Bandit 90.29 / 89.85. SEA
  with drifts 8k: AutoClass 86.95 / 87.01 (equal within the noise); Bandit 85.42 /
  84.71; **SH worse**: 86.25 / 86.78 (5 seeds: 86.23 / 86.67), because of the
  candidates (the first rung lasts 428 instances and decides which ensemble
  survives), not because of the selector. Agrawal with drifts 40k: AutoClass 89.16 /
  85.37 (although our HAT alone gives 90.49). With 16 threads AutoClass drops to
  0.8 s (Electricity 20k) and 2.5 s (8k, 14 models), with identical results.
* **AutoML selection metrics** (`evaluation_metric` in SuccessiveHalving, `metric`
  in Bandit): `accuracy` (default), `kappa`, `kappa_t`, `kappa_m`, `f1_score`,
  `precision`, `recall`. In CapyMOA 0.15.1 the bandit fails with any metric other
  than accuracy and SuccessiveHalving ignores the parameter. Effect measured with 75
  Hoeffding Trees and 20,000 instances: on Covertype the bandit goes from 60.47 % to
  70.15 % accuracy when selecting by kappa; on Electricity accuracy remains the best
  (kappa_m drops 2.4 points); SuccessiveHalving barely changes. Details in
  `docs/reports/automl-metrics/`.

### 10.11 AdaptiveModelSelection (our own online model selector) and AutoML for regression

* **What.** `fugaxml.automl.AdaptiveModelSelectionClassifier` (core
  `AdaptiveModelSelection<C>`, `automl_adaptive.rs`) is a new selector with no
  CapyMOA counterpart. Every candidate is tested and trained on **every** instance
  (in Rust, one thread per candidate with `number_of_jobs`), with no bandit
  sampling or racing. A *policy* (window w, vote size m) predicts with the best
  candidate (m = 1) on a sliding window of the last w instances, or with the
  window-metric-weighted average of the m best. By default all 12 policies
  {250, 500, 1000, 2000} x {1, 3, 5} run on the same candidate predictions, and
  the selector predicts with the policy whose own predictions scored best over
  the last 2000 instances. An ADWIN (delta 0.002) on the selector's 0/1 error
  cuts every window to the instances it kept when the error rises. Optional:
  `reset_worst` resets the worst candidates at each drift. The selection metric
  is accuracy, kappa, kappa_t, kappa_m, f1_score, precision or recall over the
  window, kept as exact incremental counts. Results are bit-identical between the
  block fast path, the instance API and any thread count; a reset at row t is
  replayed exactly by re-running only the reset candidates on the rest of the
  block.
* **Regression** (CapyMOA has none): `SuccessiveHalvingRegressor`,
  `BanditRegressor` and `AdaptiveModelSelectionRegressor` (`automl_reg.rs`). They
  select by `rmse` (default), `mae` (lower is better) or `r2` (higher is better);
  internally every score is "higher is better", and an untested candidate counts
  as -infinity. Specific rules:
  * SH and Bandit keep CapyMOA's rules (with our bandit fixes: burn-in in rounds,
    seeded generator). The best bandit arm ignores never-pulled arms: with
    negative rewards their empty mean 0 would win.
  * AMS weights its vote by inverse MSE / MAE.
  * Its ADWIN watches the scale-free error `|e| / (|e| + r)`, where r is a fading
    mean of past |e|.
  * Its first `min_window` (50) predictions are the median of the candidates. A
    FIMTDD candidate 477 off at row 3 had been chosen on a 2-row window, and that
    one row made the whole run's RMSE worse than the best single candidate's
    (linear_abrupt seed 1: 3.89 before the fix, 1.955 after; PA alone 1.956).
  * `Regressor` got a default `prequential_block` (predict then learn), used by
    `RegressionEvaluator`, so that the regressors run in parallel in the fast path.
* **Validation.** CapyMOA's own SuccessiveHalvingClassifier and BanditClassifier
  code (epsilon 0), run over fugaxml regressors with -RMSE as its
  "accuracy", gives exactly our predictions and state.
* **Measured, classification** (accuracy %, AMS defaults; "_bs" = randomised
  candidates with random_seed 1..5, mean (min-max); CapyMOA's best method in
  brackets; all on this machine):
  * Electricity 20k, 75 HT: 89.80 [AutoClass HT-only 88.35, SH 87.23], best single HT 88.26.
  * Electricity 8k, 14 models: 91.89, _bs 91.94 (91.79-92.15) [AutoClass 91.54, SH_bs 91.50], best single SRP 91.80.
  * SEA drift: 86.86, _bs 86.98 (86.86-87.09) [AutoClass 87.01 (86.91-87.05)], best single ARF 86.71. Equal to AutoClass within its spread with seeds; 0.15 pp below with default seeds.
  * Agrawal drift 40k: 90.98, _bs 91.56 [AutoClass 89.27 (89.06-89.61), 4 runs; SH 80.75], best single HAT 90.49.
  * RBF abrupt: 91.93 [SH 92.03], **0.09 pp worse**. KNN(k=3) is the best candidate for the whole stream (92.03), and SH commits to it; AMS loses about 0.1 pp switching between near-equal choices after the drifts.
  * Sine gradual: 91.91 [AutoClass 91.92 (91.84-91.98)], equal; best single ARF 91.59.

  AMS is 10-100x faster than every CapyMOA method (e.g. Agrawal 23.8 s one thread
  / 5.8 s 16 threads against AutoClass ~500 s per run). It is slower than our own
  SH and Bandit, because it trains every candidate.
* **Measured, regression** (RMSE, mean over 5 data seeds, 10-regressor pool; AMS /
  best single / our SH):
  * Friedman: 2.046 / 2.065 (ARF30) / 2.071.
  * Friedman with abrupt + gradual drift: 2.657 / 2.806 (ARF30) / 2.811.
  * Linear abrupt: 2.205 / 2.246 (PA) / 2.702.
  * HyperPlaneRegression with drift: 13.84 / 16.23 (PA) / 24.95.

  AMS beats the best single candidate on all four streams (-0.9 %, -5.3 %, -1.8 %,
  -14.7 %). The bandit is far behind (it trains one arm per instance).
* **Not changed / caveats.**
  * The defaults come from a sweep on these same streams (`docs/reports/automl-adaptive/raw/explore_ams.csv`).
  * ADWIN contributes little (at most 0.06 pp); the policy choice and the voting
    matter most.
  * `reset_worst=2` was equal or better in every classification experiment, but
    it is not the default.

## 11. Foundation models (`fugaxml-foundation`)

Decided on 2026-12-08. Guide: `docs/foundation.md`. Measurements:
`docs/reports/2026-12-08-foundation.md`.

### 11.1 Backend: Candle

Candle 0.11.1 is the tensor backend, used only for inference on CPU.

- It ships a T5 encoder-decoder (`candle-transformers`), which is the network
  of Chronos-T5, and loads `safetensors` directly. The work left was the
  Chronos tokeniser, sampling and the checks against PyTorch.
- It is pure Rust on CPU: the Python extension links no new system library
  and grows from 2.7 MB to 5.3 MB.
- Burn 0.22.1 was the alternative. A search of crates.io on the same day
  found no maintained T5 for it, so the network and the weight import would
  have been ours to write and to validate. Burn's advantage is training on
  several backends, which this first step does not use. It was not built or
  measured.
- ONNX Runtime and `tch` (libtorch) were ruled out because they add a large
  native library to every wheel, against the goal of a light install.

Costs accepted: on the test machine Candle is about 2 times slower than
PyTorch for this model at 1 and 4 threads, and Candle's T5 has no attention
mask (so no missing values and no padded batches) and scales tied-embedding
logits by `sqrt(d_model)` where T5 divides, which `chronos.rs` corrects.

If training (LoRA) proves impractical on Candle, the backend can change
without touching users: no Candle type is public, and each model lives in its
own module behind the `Embedder` and `Forecaster` traits. There is no
backend trait: with one backend it would be an abstraction with a single
implementation.

### 11.1b PyTorch as a second backend in Python

Decided the same day, after the measurements: in Python,
`FoundationModel.from_pretrained(backend="torch")` runs the official
`chronos-forecasting` pipeline, and `backend="auto"` (the default) picks it
when it is installed (`pip install "fugaxml[foundation]"`). Reasons: it is 2
times faster on CPU and batches, it gives GPU support, most users of this
feature work in Python, and training the model (LoRA) has mature tooling
there. Candle stays as the backend that needs no install and the only one
for Rust. Both sit behind the same Python class, and a test checks both
against the same reference values.

### 11.1c Continual adaptation lives in Python, on PyTorch

`OnlineAdapterLearner`, `DriftAwareFoundationLearner`, LoRA and the replay
buffers are Python modules over the PyTorch backend
(`python/fugaxml/foundation/{continual,adapters,replay}.py`). Candle can
compute gradients, but the torch backend was already the faster one and the
one with a GPU path, and an optimisation step costs far more than the Python
around it.

- LoRA is about 20 lines of our own (`adapters.py`) instead of the `peft`
  package: one more dependency for one small module was not worth it. It is
  checked with `torch.autograd.gradcheck` and by comparing every pretrained
  tensor before and after training.
- Learning happens in microbatches and never inside `predict`. The default
  head learning rate (0.2) was chosen on a stream generated with a different
  seed from the benchmark's; the adapter default (1e-4) is conservative and
  the benchmark states the value it uses.
- Drift detection does not retrain by itself: it runs the actions the user
  listed. The default actions clear the replay buffer and raise the learning
  rate, because replaying the old concept after its labels changed was the
  main obstacle to recovery in our measurements.

### 11.2 First model: Chronos-T5 tiny

`amazon/chronos-t5-tiny`: time series (the priority), 8.4 M parameters, 33 MB,
Apache-2.0, and both embeddings and forecasts. Small enough to test against
the reference on every change. Chronos-Bolt, TimesFM, MOMENT and Moirai have
no implementation in `candle-transformers`; TabPFN and TabICL likewise.

Later models: Chronos-Bolt, Chronos-2 and Chronos-3, on the torch backend
only, through the same official package (the per-family code is how the
series reaches the encoder and how the forecast comes out; everything else
is shared). The `mini` and `small` sizes of Chronos-T5 are also pinned for
Candle. A Candle port would mean writing its patching,
residual blocks and quantile head by hand for a model whose users are already
on PyTorch; not done. Its forecasts are quantiles, so the API gained
`forecast_quantiles` (for Chronos-T5, the quantiles of the sample paths)
instead of inventing sample paths for the quantile models.

The head learning rate became automatic when the second family arrived: the
embeddings of Chronos-3 are 60 times larger than those of Chronos-T5, and a
rate tuned for one diverges on the other. It is `1.5 / (1 + s)`, with `s` the
mean absolute sum of the embeddings at the first step, which bounds the first
change of an output whatever the model. A fixed normalisation of the
embedding was the alternative; it would have changed what the head sees.

### 11.3 A separate crate, compiled into the normal wheel

- Rust: `crates/fugaxml-foundation` depends on `fugaxml`; `fugaxml` does not
  know it exists and keeps its dependency list.
- Python: the bindings gain a Cargo feature `foundation`, enabled for wheels.
  A Python extra cannot switch compiled code on, and a second native package
  would need its own release pipeline for 2.6 MB. So `pip install fugaxml`
  includes the Rust backend; the extra `fugaxml[foundation]` adds the PyTorch
  one.
- The wheel is built without the crate's `hub` feature: Python downloads with
  `urllib`, so no TLS library is compiled into wheels (`ureq` with `rustls`
  is only in the Rust crate's default build).

### 11.4 Model files

Our own cache (`~/.cache/fugaxml/hub/<owner>/<name>/<revision>/`) and plain
HTTPS to `huggingface.co/<id>/resolve/<revision>/<file>` instead of the
`hf-hub` crate, whose 1.0 release brings an async runtime for two files. The
Hugging Face cache is not shared. Known models are pinned to a commit and
their weights are checked against a SHA-256 in the source.

### 11.5 Transfer learners

`TransferClassifier<H>` and `TransferRegressor<H>` implement the existing
`Classifier` and `Regressor` traits, so evaluators and ensembles take them
unchanged. They are generic over the head so that it can be saved with
`Persist`. The traits return no errors, so an input the encoder rejects is
skipped and counted (`skipped()`); it is not a panic. A one-entry cache makes
test-then-train embed each instance once.

In Python the composition is done in Python (`OnlineTransferLearner`), which
lets any existing classifier or regressor be the head without new bindings.


### 11.6 PyTorch is the backend of everything that trains

Adaptation, forecasting adaptation, several variables, covariates, masks of
missing values and the loaders for other libraries are PyTorch only. The
Candle backend stays as it was (Chronos-T5 inference without Python) and
gets no new capability: each of these features exists upstream in PyTorch,
and reimplementing them natively would double the code to keep in step with
the official models for no user who needs it today.

### 11.7 Full checkpoints

`save_checkpoint` / `from_checkpoint` are separate from `save_adapter` /
`load_adapter` because they answer different questions: "deploy these
weights" and "continue as if nothing happened". Decisions:

- `from_checkpoint` is a constructor, not a method on an existing learner:
  the checkpoint holds the settings, so the learner is rebuilt from the file
  and cannot be created with settings that contradict its state.
- The pretrained weights are not stored, only the model's id, revision,
  architecture and embedding size, which are compared on load. A model
  made with `from_torch` must be rebuilt by its owner and passed in; the
  models of the loaders record how to rebuild themselves.
- The file is a `torch.save` of a dict with a `format` number. It contains
  pickled objects (detector, buffer), so the documentation says to load only
  trusted files. A safer container was not worth a second serialisation of
  every detector and buffer.
- PyTorch's global random state is saved because LoRA dropout draws from it.
- Acceptance: a run saved, loaded and continued equals an uninterrupted run
  bit for bit on CPU, tested with every feature switched on at once, at a
  step boundary and in the middle of a microbatch.

### 11.8 Evaluation protocols

`batch_size` of `prequential_evaluation` was accepted and ignored. It now
selects the protocol, and the result names it (`results.protocol`), because
a block score and a per-instance score are different quantities. A block is
predicted in full (through `predict_batch` when the learner has it) before
any of its labels is learned. The Rust fast path stays for `batch_size=1`.

Delayed labels are a separate object (`DelayedLabels`) instead of options
of the evaluator: with late labels there is no single loop to run, the
caller decides when predictions and labels happen. Observations are keyed
by the caller, never by their values, so identical rows cannot be confused.
The original prediction is what is scored and what a drift detector is
given (`train(instance, prediction=...)`); expired and unknown labels are
counted and ignored, never learned.

Reliability of the evaluation (after 0.6.0):

- The native loop is taken only when `train` and `predict`
  (`score_instance` for anomaly detectors) are the library's own: defined
  in a module of `fugaxml` and not set on the object. Before, a subclass
  that redefined `predict` was evaluated with the native model and its
  method was never called, so the two routes disagreed. The library's
  classes that wrap the native call (`AutoClass`,
  `SuccessiveHalvingClassifier`) keep the fast loop, as before.
- `DelayedLabels.label` validates the label before it touches the pending
  entry, the clock or the metrics. Whole numbers in a float type are
  accepted as class indices (NumPy arrays of floats are common); booleans
  and fractions are not. If `train` raises, the observation is not put
  back: it was scored with a valid label, and a second training on a
  learner in an unknown state would count it twice. The error is passed on
  and counted (`train_errors`).
- What a learner computed at prediction time travels as an opaque context
  (`fugaxml/_context.py`): `predict_with_context` returns it and `train`
  takes it back. The owner of the event (the session, the evaluation loop)
  stores it and frees it with the event. The alternative, a cache inside
  the learner keyed by the instance object or by its values, fails with
  two equal instances and has no owner to bound it. The caches for the
  immediate case stay (`OnlineThresholds._last`), so a plain
  predict-then-train loop costs what it did.
- `FoundationAutoML` identifies each built candidate with a number and each
  comparison with another. A delayed prediction is scored only if every
  loaded candidate made one for it in the comparison that is running:
  scoring the incumbent alone would compare the two over different
  instances. A candidate retired before the label arrives loses its
  prediction; nobody inherits it.
- The windowed anomaly evaluator stores its window in two bounded deques.
  The cumulative evaluator keeps the exact AUC of the stream, which needs
  every pair; they are now held in typed arrays (9 bytes per instance
  instead of two Python lists). The history of windows is a separate limit
  (`max_windows`).

Cost, measured on the development machine (16 virtual cores, no GPU; best
of 3 to 5 runs, commit `4a231ea` against this change):

| | Before | After |
|---|---|---|
| `HoeffdingTree`, native loop, 200,000 instances of 10 attributes | 0.053 s | 0.053 s |
| `HoeffdingTree`, Python loop, 20,000 instances | 0.090 s | 0.094 s |
| `DelayedLabels` with `NaiveBayes`, 20,000 observations | 0.095 s | 0.114 s |
| `OnlineThresholds` over `BinaryRelevance`, 20,000 instances | 0.131 s | 0.137 s |
| Windowed anomaly evaluator, 1,000,000 updates, window 1,000 | 0.402 s | 0.403 s |
| the same: pairs kept | 1,000,000 | 1,000 |
| the same: memory traced by `tracemalloc` | 17.0 MB | 0.14 MB |

The label validation costs `DelayedLabels` about one microsecond per label.

Composition and incremental reading (`fugaxml.preprocessing`, after 0.6.0):

- A transform has `update(x)`, once per event, which takes the values into
  its state and returns their representation, and `transform(x)`, which
  changes nothing. We did not copy the pair `learn_one` / `transform_one`
  of River: with two calls per event, features that depend on the order of
  the readings (a lag, the time since the last one) need the transform to
  know whether the reading it is asked about is already in its history.
  One call that does both has one meaning.
- A transform uses the current values for its own statistics (the scaler
  includes the reading it scales). That is not leakage: the values are
  known when the prediction is made. No transform sees a label.
- `Pipeline` is a learner. The representation computed when an event is
  first seen is the context of that event (phase A): the learner trains on
  it when the label arrives. Recomputing it then would use a state that
  later events have changed, and would update the state twice.
- The entity and the time of a reading are columns of the instance.
  Instances stay what they are (a vector and a schema), and every stream,
  evaluator and session works unchanged. The price: an entity is a number.
- A reading older than the last one of its entity does not change the
  history. Inserting it would need the whole past of the entity; treating
  it as the newest would put a future reading in its lags. Its features
  are missing, and it is counted.
- Entities are bounded by count (the one seen longest ago goes) and
  optionally by silence. Expiry by silence is checked for the entity that
  reports and for the ones seen longest ago; it is exact for the first and
  a way to free memory for the rest.
- State and arithmetic are in the Rust core (`transform.rs`), serialised
  with the format of the models, so a pipeline can be pickled.
- `CSVChunkStream` takes a declared schema and does not infer one: an
  inferred encoding depends on the rows read so far, and a chunk with one
  class would get another. It has no `_take`, so it is evaluated by the
  Python loop; the native loop needs the whole stream in memory.
- `IterableStream.restart()` does nothing before the first read, so the
  default `restart_stream=True` of the evaluation works with a generator,
  and raises after it if the source cannot be read again, instead of
  evaluating an empty stream.
- The first mechanism of recovery is pickle, as the roadmap proposed, and
  the session checkpoint is built on it: a directory with `session.pkl`
  (format number, kind, version, state) and the learner saved by its own
  method when its class can read it back, else pickled. The formats that
  existed are reused: the models of the core keep their checked binary
  format inside the pickle, and the foundation learners and
  `FoundationAutoML` their own checkpoints. What was missing was small:
  the classification metrics could not be pickled.
- A checkpoint is written to a new folder and renamed over the old one.
  A reader that finds the folder missing and the `.old` one present was
  interrupted between the two renames and reads the old one.
- The session does not know its source. `position` is an opaque value the
  caller stores with the state, because only state and position saved
  together can be consistent. In the Kafka example the session is the
  source of truth and the committed offsets are for monitoring: restoring
  state from one place and offsets from another is how work gets lost or
  repeated.
- Deduplication remembers the last N labelled keys with their
  predictions, not a set of all keys ever seen: memory must be bounded,
  and a repetition comes soon after the original or not at all. A
  repeated reading returns the first prediction instead of raising,
  because the producer that retried expects an answer.
- Early labels are held, bounded, instead of being refused for the caller
  to retry: a broker cannot be asked to redeliver one message later.
- One session per partition, not one per machine or one for all: the
  partition is the unit that moves between workers, so it is the unit of
  state. Machines share the model of their partition.
- The anomaly detectors were made faster only by changes that leave every
  score bit for bit the same (checked against scores recorded before, by
  every route, and across a save and load): they are ports whose results
  were compared with CapyMOA, and that comparison must keep its meaning.
  What changed is how the work is done. Half-Space Trees end a window by
  visiting the nodes that were used, not the whole tree. LODA finds the
  counts of every candidate histogram by searching the sorted window, and
  projects an instance once for scoring and learning. RS-Hash hashes an
  instance once per component and remembers the cells of its window. The
  Random Cut Forest computes the sides of a box once per node and, given
  a block, goes tree by tree, so that one tree stays in the processor's
  cache; each row still adds its trees in the same order. The streaming
  isolation forest does the same with blocks, and rescans a node's range
  after a removal only when the instance removed had its lowest or highest
  value. The same three forests accept
  `number_of_jobs`: the trees run apart over runs of rows and their values
  are added afterwards in the order of the trees, so threads cannot change
  a score; the pool is not part of the saved model. `StreamRHF` keeps
  recomputing its kurtoses: running moments would change the rounding and
  either the saved format or the exactness of a restored model. The new state
  (cells, node lists) is derived, is not saved, and is rebuilt after
  loading, so the model format did not change.
- Not done, because it would change results or resource use: histograms
  of fixed bins in LODA, a decay instead of a window in RS-Hash, and
  another hash.
- Probabilities get their own evaluators instead of new columns in
  `ClassificationEvaluator`: that one receives classes, not
  probabilities, and its `roc_auc` keeps its meaning (the AUC of the
  classes predicted) for whoever compares with earlier results. The two
  numbers are documented side by side.
- The cumulative probability metrics count on a grid of 1,000 intervals:
  an exact AUC needs every score, which a stream without end cannot
  keep. The error is bounded by the grid (measured: 0.00002 in ROC AUC,
  0.0009 in PR-AUC) and the window variant is exact. Brier, log loss and
  calibration are sums and are exact in both.
- Unknown labels are -1 inside the 0/1 vector, not a separate mask
  argument: one value travels through `label`, checkpoints, held labels
  and evaluators without changing any signature. A learner says that it
  learns from such targets with `accepts_unknown_labels`, and
  `DelayedLabels` refuses a partial label for one that does not.
- Partial labels are scored per delivery, each label once. Exact match
  over an observation labelled in parts is therefore that of its parts;
  it is documented rather than delaying every score to the last label.
- A classifier chain refuses partial targets instead of guessing the
  missing links.
- Macro-F1 in model selection is computed from the counts of the whole
  comparison, not as a mean of per-instance F1, which is another metric.
- Intervals: adaptive conformal inference (Gibbs and Candes, 2021) over a
  sliding window of the regressor's own prequential errors. It needs
  nothing from the regressor but `predict` and `train`, so it wraps all of
  them, and its guarantee (long-run coverage) does not depend on the
  data staying the same. The state is in the Rust core; the wrapper is
  Python.
- Active learning, semi-supervised evaluation and incremental feature
  importance are left for later, as the roadmap orders them.
- Monitoring is one callback, `on_metric(name, value)`, on the session,
  not a dependency on a metrics library: the session is where latency,
  labels, expirations and checkpoints meet, and a name with a number maps
  to any backend. Prometheus is an example file. The callback gets no
  key, so that an exporter cannot turn keys into series by accident.
  Counters are reported as differences from the last report, computed
  after each `predict` and `label`, instead of a call at every place a
  counter grows: one place to keep right. Drifts and model changes are
  read from what learners already expose (`telemetry`, `n_drifts`); a
  learner that exposes neither reports none. Levels (`gauges()`) are
  computed on demand because a scrape asks every few seconds and an
  observation arrives every few microseconds.
- The final experiment scores every reading against the truth of the
  simulation, also those whose label never arrived: scoring only what was
  labelled would leave out 15 % by construction. The restart is checked
  by comparing every prediction with the run that was not interrupted.
  Recovery after the drift is the PR-AUC of every 3 days against the 9
  days before it: with 2.5 % of positives a shorter piece has too few.
- In the comparison with other libraries, blocks with immediate learning
  and blocks with delayed feedback are separate tables: the second
  measures a model that is behind its labels, and mixing them would make
  either look like the other.
- Infinite values are refused, not cleaned: `Schema::validate_features`
  in the Rust core, the one place every call with features goes through,
  returns an error. Turning them into missing values silently would hide
  a fault of the source; computing with them (what was done) destroyed
  linear models for good. The scan costs within the noise of the fastest
  model (`docs/reports/2026-12-23-stability.md`).
- An error of the monitoring callback is counted and warned once, not
  raised: monitoring is not a reason to lose an observation, and the
  callback runs in the middle of `predict` and `label`, where raising
  leaves the session half way.
- Models of earlier releases are checked by saving them with the release
  itself, installed from PyPI in CI, not from files kept in the
  repository: 50 models are 18 MB, and files written once say nothing of
  the releases to come.
- The capability matrix is generated, not written: a script runs every
  learner through each case and a test compares its output with the page.
  Writing it by hand would have said that every regressor takes missing
  values; running it found one that ended the process.
- `fugaxml.deep.TorchLearner` is Python over PyTorch and adds no neural
  code to the Rust core. It follows the conventions of
  `OnlineAdapterLearner` (store in `train`, step every `update_every`,
  `flush`, replay buffers of `fugaxml.foundation.replay`,
  `save_checkpoint` / `from_checkpoint`) but shares no class with it: that
  one trains a head on a frozen encoder, with its own scaling and
  penalties, and this one trains a whole module that it knows nothing
  about. The optimiser is given as a builder, not as an object, because it
  has to be made for the parameters after the module is on its device and
  again when a checkpoint is restored.
- A checkpoint pickles the module, the loss and the optimiser builder
  when Python can, and otherwise asks for them at restore, by name. The
  weights are always saved apart, so a module built again receives them.
- The Kafka worker is an example, not an API of the library: the choices
  in it (assignor, checkpoint cadence, what to do with a lost partition)
  belong to the deployment. Its test runs against a real broker and is
  skipped without one.
- Arrow and Parquet are not dependencies. `IterableStream` takes chunks of
  arrays, which is what `pyarrow` batches convert to; the example is in
  the guide and its test runs where `pyarrow` is installed.

### 11.9 Chronos-3 instability after a drift

Reproduced before changing anything (`bench_chronos3.py`). Cause: after a
change of labels the head is confidently wrong on embeddings of large norm
(loss near 19), the gradient it sends into the adapters is about 40 times
larger than the head's own, and the drift action multiplied the adapters'
rate by 5 during exactly that period. Fix: the boost applies to the head's
rate only. The expected results of existing tests were not changed. The
report has the variants that were tried and rejected (separate clipping,
freezing the adapters in the window, a lower adapter rate).

### 11.10 Multi-label is its own contract

A `MultiLabelSchema` answers False to both `is_classification()` and
`is_regression()` and raises on `get_num_classes()`, so that a learner
written for one class per instance fails loudly instead of training on a
misread target. Metrics are percentages like the classification ones. A
label without positives has no F1 and is left out of the macro average
(NaN when nothing is defined) instead of being counted as 0 or 100, both of
which would be invented numbers.

### 11.11 Forecast adaptation and what was measured

`OnlineForecaster` trains LoRA on each family's own quantile loss, on pairs
cut from already observed values. It is off by default and its default rate
is 1e-5, because the measurements show a gain in one case of six and a loss
at 1e-4 in others. Several variables and covariates are exposed on
`forecast_quantiles` with positional alignment and no timestamps: the
Chronos API has none either, and inventing a timestamp layer would be new
semantics to maintain.

### 11.12 AutoML for foundation models

A new learner (`FoundationAutoML`) instead of the existing
`fugaxml.automl` selectors, which keep every candidate in memory at once:
with foundation models the memory of the candidates is the constraint. Two
candidates at most are loaded (incumbent and challenger), compared on the
same instances by predictions made before the labels, and all the time
spent on challengers is counted against the budget. One pass over the
candidates is the default; `cycles=None` keeps trying the losers again,
because a choice made before a drift is not informed about what follows it.

### 11.13 Loaders for other libraries

`load_timesfm` and `load_moment` are thin functions over `from_torch` in one
module, so the architecture-specific code (padding, masks, which output is
the embedding) is not spread over the learners. `from_torch` gained an
optional `forecast` function with a fixed contract; capabilities are listed
explicitly in `model.capabilities` instead of being inferred from the class.

### 11.14 Research results decide what enters the API

Four techniques were measured as patches in a script before any code went
into the library (`docs/reports/2026-12-10-foundation-research.md`), each
with a baseline and an acceptance criterion written before the run. Only
shrinking the head at a drift met its criterion and became an option
(`"shrink_head"`); adaptive-rank LoRA, Learning without Forgetting with a
teacher and the calibration signal did not, and their code stays in the
script. Defaults were not changed by any of them.

### 11.15 Multi-label learners wrap the single-label ones

`BinaryRelevance` and `ClassifierChain` (`fugaxml.multilabel`) are written
in Python over any classifier of the library, one per label, instead of new
Rust models: the per-label learners are where the time goes, and they are
already in Rust. A chain passes the earlier labels as extra nominal
features (the true ones when training, its own predictions when
predicting). CapyMOA has no multi-label learners, so the chain was
cross-checked against river's (`docs/reports/2026-12-11-multilabel.md`).

### 11.16 One forecaster for one or several series, with a checkpoint

Covariates and several variables are options of the same
`OnlineForecaster`, not another class: its history is a matrix whose rows
are the variables, then the past-only covariates, then those known ahead,
and a training pair is cut from it as a whole. The loss is computed on the
variables only, and the future of a past-only covariate is never given to
the model. `OnlineForecaster` and `FoundationAutoML` have checkpoints with
their own format number; the selector saves the learners it has loaded with
each learner's own method and asks the caller only for what a file cannot
hold (`restore`).

### 11.17 Masked embeddings are an option, not the default

`missing="mask"` pools over the positions that hold observed values. It was
measured against forward filling
(`docs/reports/2026-12-11-foundation-missing-embeddings.md`): better for
long gaps, slightly worse for single missing values. Since neither wins
everywhere, the default stays `"error"` and the user chooses.

### 11.18 Other families: a loss of their own, token ids, and no Moirai

A model outside the Chronos families adapts its forecasts by bringing its
own training loss (`from_torch(..., forecast_loss=...)`): the forecaster
cuts the pairs and takes the steps, the model decides what the loss is.
`load_timesfm` does this with TimesFM's loss. A text encoder fits the
existing contract by making an instance the token ids of a text
(`load_text_encoder`, `model.tokenize`), so nothing else in the library had
to learn about text. Moirai was not given a loader: its weights are under
CC BY-NC 4.0.

### 11.19 Irregular sampling: a grid chosen by the user

The models read values at a fixed step. `OnlineForecaster(frequency=...)`
puts timestamped observations on that grid (mean within a step, missing
value for an empty step) rather than modelling time continuously, which no
supported model does. `DelayedLabels` takes timestamps to measure and limit
delays in time (`max_delay`); expiry happens inside the calls, there is no
timer.

### 11.20 Several variables in a window: side by side, jointly on request

An instance stays a flat vector; `variates=n` says it holds `n` series of
equal length. Each goes through the encoder and their embeddings are
concatenated, which works for every model. `joint=True` is separate and
off by default because only Chronos-2 and Chronos-3 have it and it was
measured as a small addition (`docs/reports/2026-12-11-foundation-variates.md`);
it is the option to choose when the class is in how the variables relate.

### 11.21 Ensembles of chains are offered, not recommended by default

`EnsembleOfChains` improved macro-F1 with unstable base learners on small
label sets and lowered it where labels are rare, for 5 to 10 times the
time (`docs/reports/2026-12-11-multilabel.md`). It stays a plain option.

### 11.22 Evaluation on a grid scores what was observed

`rolling_origin_evaluation(..., timestamps=...)` scores a forecast against
the mean of the observations of each later grid step and skips empty
steps: it is what a user has. The benchmark that scores against the true
signal does so in its own script, because only a constructed case has one.

### 11.23 Long texts: pieces encoded apart, one mean

`load_text_encoder(chunks=n)` cuts a text into pieces, encodes each and
takes the mean weighted by tokens, inside the encoder, so learners,
streams and checkpoints see one embedding of the usual size. Measured as
good as one pass of 512 tokens at half the time, and not limited to 512
(`docs/reports/2026-12-11-foundation-text.md`). It is off by default: it
lowered Naive Bayes on frozen embeddings.

### 11.24 The default text encoder stays

bge-small measured 1.4 points better with LoRA and 8.6 better frozen, at
about twice the time. The default is not changed on one dataset; the guide
gives the numbers.

### 11.25 The PyTorch layer is Python; everything else is the Rust core

A loop over instances or labels outside the PyTorch layer belongs in Rust,
and Python stays a thin interface. A piece is moved only with a run before
and a run after that compare every prediction, and a test that keeps the
two paths equal (`docs/reports/2026-12-11-rust-core.md`). Classes of the
user and foundation learners keep the Python loop, since they are Python.

### 11.26 Thresholds per label are a wrapper, and off by default

`OnlineThresholds` learns one threshold per label from the probabilities a
learner gave before training (two histograms per label, best F1). It is a
wrapper and not the default of any learner: measured, it raised macro-F1
in 16 of 20 runs and lowered exact match in 11
(`docs/reports/2026-12-11-multilabel.md`). A threshold of 0 is excluded:
it answers a label for every instance and measured worse.

### 11.27 Variables of different lengths: repeated up to the fastest rate when encoded jointly

`variates` takes the length of each variable. Each on its own, a variable
is a series of its length. Jointly, the variables are taken to cover the
same span of time: each value of a slower one goes at its moment and is
repeated over the steps since the value before it. Three versions were
measured (`docs/reports/2026-12-11-foundation-variates.md`). Values at
the end of the window lose the moment of each value: 80 % against 99 % in
a task where the class is how two sensors relate. Each value at its
moment with the steps between masked keeps it, but leaves Chronos-2 with
patches that are mostly empty: 2 points below repeating on two of three
real datasets, and 82 % against 92 % with LoRA in that task. Repeating is
also the usual practice. Adapters in the mixing layers are an option, off
by default: 0.1 to 2.1 points, and on by default would change results of
learners in use.

## 12. From anomaly scores to alerts (`fugaxml.alerts`)

Measurements: `docs/reports/2026-12-23-anomaly-alerts.md`.

### 12.1 One contract for every stage

A stage reads one number per instance and gives one back. It answers for
a score from the scores before it and learns it afterwards (`update`), so
a score never takes part in its own calibration. A
threshold or a rule gives 1.0 or 0.0, which lets rules follow thresholds
in the same chain. `transform` answers without learning; for a rule with
memory it is the answer the rule would give next.

The state of all stages is one enum in the Rust core
(`crates/fugaxml/src/alerts.rs`) behind one Python class, as the rule on
loops asks (11.25): a pipeline over an array runs each stage in Rust. A
stage is saved with the format of the models, under a kind of its own, so
`FORMAT_VERSION` did not change and files of 0.7 are read as before.

A NaN score gives 0 and is not learned; an infinite score is answered and
not learned. Either would otherwise stay in a window or in a mean for
good.

### 12.2 Where each stage comes from, and where it departs

The outputs were checked against an independent implementation where one
exists; section 1 of the report has the figures.

- **`ConformalScoreCalibrator`**: one minus the conformal p-value
  (Laxhammar and Falkman, 2013), `below / (n + 1)`, not the plain rank
  `below / n`. With
  `n + 1` the guarantee holds as stated: on exchangeable scores, at most a
  share `a` of the outputs is `1 - a` or more.
- **`RollingQuantileCalibrator`**: ours. The same window read as an
  empirical distribution with ties counted by half; it reaches 1 and
  gives 0.5 on a run of equal scores. It has no guarantee of its own.
- **`GaussianTailCalibrator`**: the one-sided Gaussian tail of Ahmad et
  al. (2017). Our default `short_window_size` is 1, not 10: with 10
  the output is the tail of an average of ten scores, not the probability
  of one, and a threshold on it no longer means an alert rate.
- **`AnomalyLikelihood`**: NuPIC's `anomaly_likelihood.py`, read from the
  source: defaults, the skipped learning period, the floors of the mean
  (0.03) and the variance (0.0003), the two-sided tail, and the rule that
  holds the scores after the first of a run at 0.999. The code is followed
  where its docstring disagrees (re-estimation every 100 scores, not 10).
  Not included: NuPIC's null distribution for a flat input signal (the
  stage sees scores, not the signal), and NAB's log transform and spatial
  anomaly.
- **`SPOTProbabilityCalibrator`**: written from the paper (Siffer et al.,
  2017, algorithms 2 and 3). The authors' code is GPLv3 and was read for
  reference, not translated. Differences from it: the initial threshold is
  the interpolated quantile (the authors take one sorted
  element, which leaves one peak fewer); the roots of Grimshaw's equation
  are found on a grid with bisection instead of by minimising a sum of
  squares; the exponential candidate is compared with its true
  log-likelihood; and at most `max_peaks` peaks are kept, for bounded
  memory. The probability is the quantile formula of the paper inverted,
  which the paper does not write down: the output passes `1 - q` exactly
  when the score passes SPOT's threshold (tested). The fit equals SciPy's
  `genpareto.fit` to 2e-3.
- **`DynamicThreshold`**: the threshold of Hundman et al. (2018) applied
  to the last score of a sliding window. Not included from
  Telemanom's code: the error buffer around each anomaly, the second pass
  on inverted errors and its minimum-size guards. `z` runs from 2.5 to
  10 as in the paper.
- **`QuantileThreshold`**: River's `QuantileFilter` idea with two changes:
  the quantile is exact over a window (River estimates it with P² over the
  whole stream, which never forgets), with the conformal rank, and the
  comparison is strict, so a run of equal scores does not alert.
- **`StaticThreshold`**: at least the threshold, as River's
  `ThresholdFilter`.
- **`AdaptiveThreshold`, `Hysteresis`, `ConsecutiveAnomalies`,
  `AlertCooldown`, `AnomalyEnsemble`**: standard practice, written here.
- **`DriftAdaptiveDetector`**: ours, see 12.5.

### 12.3 `|` joins built objects, and the schema stays

`StandardScaler(schema) | RobustRandomCutForest(schema) |
ConformalScoreCalibrator() | QuantileThreshold(0.995)`. Calibrators and
thresholds take no schema because they read scores. Transforms and
detectors keep theirs: they are built with it today, and making every one
of them build itself on its first instance would change classes in use
for a shorter line. The existing `preprocessing.Pipeline(schema, ...)`
for classifiers is unchanged.

A pipeline is a detector too (`score_instance`, `train`), with the value
after its last calibrator as its score, which is what lets an ensemble
take pipelines and the evaluation functions take a pipeline.

### 12.4 Anomalies enter the calibration windows

Except in SPOT, which is defined that way, a score that alerts is learned
like any other. River's filters have an option to keep alerts out of the
detector. We did not add one to the calibrators: it makes an alert
self-sustaining after a change of level (nothing above the threshold is
ever learned, so everything stays above it). The price was measured: the
readings of an incident fill the top of the window, and after a few of
them the next ones no longer rank in the top 1 %. `Hysteresis` after the
calibrator is the answer the guide gives.

### 12.5 `DriftAdaptiveDetector` is offered, not recommended by default

It replaces a detector when ADWIN sees its scores change. On the
synthetic stream with a change of level it replaced detectors 10 to 39
times in 60,000 instances (incidents and the seasonal cycle move the
scores too) and changed neither the AUC nor the incidents detected by
more than the spread between seeds, for four detectors. The detectors of
FugaxML forget by themselves. It stays for detectors that do not, with
this said in its documentation.

### 12.6 Incident metrics

An incident is a run of positive labels and is detected by any alert
inside it. This is the existence reward of Tatbul et al. (2018) with
`alpha = 1`, and the criterion of point-adjust (Xu et al., 2018) without
rewriting the labels, which is what inflates point-adjusted F1 (Kim et
al., 2022). Since "any alert" is satisfied by alerting always, the
function reports false alarms next to it, as runs of alerts that touch no
incident. No single figure of merit is computed.

## 13. Online deep learning, second round (`fugaxml.deep`, 0.9.0)

Measurements: `docs/reports/2026-12-27-deep-learning-0.9.md`.

### 13.1 Unknown labels are masked by the learner, not only by its losses

A multi-label target holds -1 for a label that is not known, the
convention of `DelayedLabels`, `OnlineThresholds` and the evaluators.
`TorchLearner` multiplies the loss by the mask of known labels and
divides by their number, so any loss that returns one value per label
becomes a masked loss, including those of PyTorch that know nothing of
-1. The default binary cross-entropy and the focal losses also return 0
there on their own: a focal loss given -1 as a target would compute a
power of a negative number. There are no separate `Masked...` classes: a
loss that was not masked would be wrong whenever a label is missing, so
the masked one is the only one. With every label known the values are
those of 0.8.

An instance with no known label is dropped in `train`: it would add a row
that changes nothing, and with an optimiser that keeps momentum a step
made only of such rows would still move the weights.

### 13.2 `AdaptiveFocalLoss` returns, with the thresholds it needs

It was removed in 0.8.0 and asked back for 0.9.0 to be measured with
`OnlineThresholds`. The measurement says what the documentation now says:
alone it over-predicts; with learned thresholds it recovers (macro-F1
56.7 to 62.6) and remains behind the plain focal loss at 0.5 (66.3) on
the one stream tried. The default loss is unchanged, and the loss is not
recommended over `FocalLoss`. It is still FugaxML's own weighting, not a
published method.

### 13.3 Mixed precision is for GPUs

`mixed_precision=True` uses `torch.autocast` with float16 and a
`GradScaler` on CUDA; the loss is computed in float32 on the outputs cast
back, so no loss needs to be safe in half precision. On a CPU the option
is accepted and does nothing: with bfloat16 autocast PyTorch 2.11 and
2.15 failed to build an LSTM on two CPUs, and a checkpoint written on a
GPU has to load on a machine without one. It is off by default because it
was slower for every module but the largest ones measured.

### 13.4 Targets are standardised with running statistics

`normalize_targets` keeps the count, mean and squared deviations of the
targets given to `train` (Welford) and scales each micro-batch, replayed
targets included, with the statistics of that moment. Early steps were
therefore scaled differently from later ones; the alternative, fixed
statistics from a warm-up, would need a parameter and would not follow a
level that moves. The statistics are in the checkpoint, whose format is
now 2.

### 13.5 Forgetting and plasticity are computed from a matrix the user fills

`continual_metrics` takes the scores per task after each task and
returns the published quantities (Lopez-Paz and Ranzato 2017; Chaudhry et
al. 2018; Riemer et al. 2019). It does not run the tasks: what a task is,
and its test set, belong to the experiment. No paper read defines one
formula called plasticity, so two are offered under their own names:
`learning_accuracy`, which needs only the matrix, and `intransigence`,
which needs a reference model trained on the tasks together. It is plain
NumPy: the matrix has one row per task.

### 13.6 Multi-label probability metrics reuse the binary ones

`MultiLabelProbabilisticEvaluator` holds one `ProbabilisticEvaluator`
(counts in the Rust core, fixed memory) per label and averages over the
labels where a metric is defined, as `MultiLabelEvaluator` does for F1.

## 14. Data sources, feature engineering and adapters (0.9.0)

Measurements: `docs/reports/2026-12-27-data-integration.md`.

### 14.1 One encoding for every table

`PandasStream`, `PolarsStream`, `ArrowStream` and `ParquetStream` share
one function that turns a table into `(X, y)` for a schema; each library
contributes two small functions (encode a column, list its distinct
values), written with that library's own vectorised calls
(`pyarrow.compute.index_in`, `pandas.Categorical`, a Polars `Enum` cast).
The same data therefore gives bit-identical instances through any of
them, which a test checks. The encoding is not in the Rust core: the
columns live in the memory of those libraries, and their kernels already
do the work without a copy per value.

A frame in memory is encoded once into arrays (`_ArrayStream`), which
gives it the evaluation loop of the Rust core, `seek` and `len`. Arrow
batches and Parquet files go through `IterableStream`, one batch in
memory. Polars is read with Polars, not through Arrow, so it does not
need `pyarrow`.

### 14.2 The schema is given, or read by naming the target

Sources read as they go have always needed the schema, because a chunk
may lack a class or a category. That stays. For data that can be read
twice (a frame, a table, a file) `target=` reads the schema with one pass:
numeric and boolean columns are numeric, the others nominal with their
values sorted, the classes the sorted values of the target (numbers in
numeric order). A reader that can be read once refuses, with a message,
instead of consuming itself.

### 14.3 Unknown categories: missing by default, everywhere

A value of a nominal column that the schema does not declare is a missing
value (`unknown="missing"`, the default) or an error (`unknown="error"`)
in every source, the same two choices `CSVChunkStream` already had; a
class that is not declared always raises, because there is nothing to
learn it as. The transforms follow the same rule on what reaches them:
`OneHotEncoder` and `FeatureHasher` give such a value no column, and
`Imputer` now replaces it like a NaN (before, it let it through and the
learner behind refused it). Learners given an undeclared category
directly still refuse it: the capability matrix says which.

A third choice, growing the schema, was not added: every learner sizes
its statistics from the schema when it is built.

### 14.4 Robust and min-max scaling, rolling variance and quantiles

`RobustScaler` keeps the last `window_size` values of each column sorted
(the `Ranked` window of `fugaxml.alerts`) and uses their exact median and
quantiles, with NumPy's interpolation, so its output can be checked
against scikit-learn's on the same window. An approximate quantile over
the whole stream (P squared, as in River) would use less memory and
never forget; a scaler for streams should forget. `MinMaxScaler` is
cumulative by default, as in River, and takes a window for the same
reason. A column whose quantiles coincide is centred and not divided, as
in scikit-learn.

`RollingVariance` and `RollingQuantiles` are separate from
`EntityFeatures`: adding them there would change what an `EntityFeatures`
saved by 0.9 contains, and saved models of the current format must keep
loading.

### 14.5 `FeatureHasher` is scikit-learn's hash

MurmurHash3 (32 bits, seed 0) of the name of a numeric column or of
`name=category`, the absolute value modulo `n_features`, the sign of the
hash as the sign of the value: the output equals scikit-learn's
`FeatureHasher` on the record `{name: value}`, which tests check on
records with names never seen. A model trained on hashed features in
scikit-learn sees the same columns here. For a schema the places are
computed once, when the transform is built; `transform_record` hashes
free records in the Rust core.

### 14.6 Feature selection keeps the width

A learner sizes itself from the schema, and a column that changes meaning
under it is worse than noise. So `SelectKBest` and `VarianceThreshold`
return unselected columns as missing values (NaN) and leave the width
alone; the selection can then follow the stream. They were first returned
as 0, and the measurement refused it: a naive Bayes that had seen real
values in a column and then a run of zeros fell to chance (49.9 %), while
with missing values it kept its accuracy (96.5 %). The cost is that
selection does not make the learner cheaper, and that the learner has to
accept missing values. Scores are the ANOVA F statistic (classification) and
the squared Pearson correlation (regression), kept from running sums and
equal to scikit-learn's `f_classif` and `r_regression` on the data seen.

Selection with a target is the first transform that needs the label. A
`Pipeline` already hands back, with each label, the representation it
computed when the instance was seen; it now also keeps what each such
transform received, and calls `learn_target` with it. Late labels are
therefore scored with the values of their own instance.

### 14.7 Adapters wrap objects and import nothing

`fugaxml.adapters` calls the methods of the model it is given
(`learn_one`, `partial_fit`, `fit_partial`, `fit`), so FugaxML gains no
dependency and no version to track. They go one way, into FugaxML: the
purpose is to move a working system here in steps. River gets dicts with
categories by name and the class index as target; scikit-learn gets every
class at the first `partial_fit`; a PyOD detector, which cannot learn
incrementally, is refitted on a window every `refit_every` instances,
which is what its users do by hand. The detectors derive from
`AnomalyDetector`, so they compose with the alert stages.

## 15. WebAssembly (`fugaxml-wasm`, 0.9.0)

Measurements: `docs/reports/2026-12-27-webassembly.md`.

### 15.1 A separate crate over an unchanged core

The core already compiled for `wasm32-unknown-unknown` once its `parallel`
feature (rayon) was off; only `eval.rs` reads a clock, and the bindings do
not use it. So the bindings are a crate of their own, and the core has no
`cfg(target_arch = "wasm32")`. The crate is a member of the workspace and
not a default member: `cargo build` and `cargo test` at the root do not
build it, `build.sh` does, for the wasm target.

### 15.2 Learners by name, parameters as an object

The Python bindings have one class for each learner, with every parameter
in its signature. Doing the same here would be hundreds of lines for each
learner, and a second list of defaults to keep right. Instead there are
five classes (`Classifier`, `Regressor`, `AnomalyDetector`,
`DriftDetector`, `Stream`) built with a name, and the parameters are an
object laid over the defaults: the configuration structs of the core
already derive serde, so the defaults are serialised, the fields given
replace theirs, and the result is deserialised. This gives, with no code
for each parameter, `defaults(name)` for a form (the playground's forms are
generated from it), an error that lists the valid names for a field that
does not exist, and serde's own message for a value of the wrong kind. The
object crosses as JSON text so that `200` reaches an integer field as an
integer. The price: parameter names are the core's (`n_trees`), not the
Python API's (`ensemble_size`), and TypeScript checks the learner's name
but not the fields of its parameters.

### 15.3 The defaults are the Python API's

Where a Rust `Default` and the Python API differ (a single Hoeffding tree:
split confidence 1e-7 with pre-pruning in Rust, 0.001 without it in
Python), the bindings take the Python value. The test of the package
compares 33 results with the Python API, and a user who moves a model
between the two gets the same numbers.

### 15.4 Evaluation in slices, and a worker for it

A WebAssembly call blocks its thread. `Prequential.run(n)` processes `n`
instances and returns, so that a caller can draw between slices; the
worker is that loop behind messages. The worker receives descriptions
(plain objects) of the stream and the learner and builds them itself,
because a WebAssembly object cannot be sent to another thread. One file
serves a browser (a module worker) and Node.js (a worker thread). Threads
inside a module (shared memory, which needs cross-origin isolation headers
that a documentation site on GitHub Pages cannot set) are not used: to run
several models at once, the playground starts one worker for each.

### 15.5 Two builds in one package

`wasm-bindgen` makes glue for browsers (the module is fetched) and for
Node.js (read from disk, synchronously, and loadable with `require`). The
package carries both, chosen by the `exports` conditions of `package.json`,
with one `init()` in both so that the same program runs in both. The
module is in the package twice (597 kB packed); one copy shared by two
hand-written loaders would save 280 kB of download and add code to keep
right in every bundler.

### 15.6 What differs from native

`ln`, `exp`, `sin` and `cos` come from the C library in a native build and
from Rust's `libm` in WebAssembly, and may differ in the last digits.
Learners were identical in 32 of 33 results; the `RandomRBF` generator is
not bit-identical (4.3 % of its values, up to 4e-14). Nothing was changed
to hide this: making the native build use Rust's `libm` would change
results that users of the Python API already have.

### 15.7 The playground is a page of its own in a frame

The documentation site swaps pages without reloading them, which does not
run a page's module scripts again. The playground is therefore a
self-contained page (`docs/playground/app.html`) shown in a frame by
`docs/playground.md`; it follows the light or dark scheme of the page
around it. It has no dependencies: the chart is drawn on a canvas, with a
table of the same values under it. Its colours are fixed by slot (a model
keeps its colour while it is in the list) and were checked for
colour-blind separation on both backgrounds.
## 16. Production reliability (0.9.0)

Measurements: `docs/reports/2026-12-28-production-reliability.md`.

### 16.1 How a checkpoint is written

A new checkpoint is written to `<directory>.new-<random>`, every file and
the folder are flushed to the disk (`fsync`), the checkpoint in place is
renamed to `<directory>.old`, and the new one is renamed into place.
Before 0.9 the files were written and renamed without flushing: a rename
is atomic for processes, but after a power cut a file system may show the
new name with none of the data. The flush is what the extra milliseconds
of a save pay for (7 ms instead of 2 for a small session).

The temporary name is random because two workers may be writing the same
partition at once (that is the case 16.3 exists for), and a fixed name
would let one delete the other's files.

Single files (`model.save`, the checkpoints of the PyTorch learners) go
through the same steps in one helper (`writing`), and the models of the
Rust core through `persist::write_atomic`.

### 16.2 Damage is detected, and only damage falls back

`MANIFEST.json` holds the size and a BLAKE2b hash of every file, and a
hash of itself: a test that flips one bit at 71 places of a checkpoint
found that a flip inside the manifest could go unnoticed without it.
Restoring checks the manifest first.

A damaged checkpoint (`CheckpointDamaged`) is replaced by `<directory>.old`
with a warning, and the session says so in `recovered`. A checkpoint that
is whole but of a newer format, or not a session, raises `CheckpointError`
and nothing falls back: restoring an older state in silence because the
software is the wrong version would hide a deployment mistake. A
checkpoint written before 0.9 has no manifest and is restored unchecked.

Keeping the previous checkpoint doubles the disk a state folder uses. It
is the default because the alternative, when the only checkpoint is
damaged, is to learn everything again; `keep_previous=False` is for
whoever keeps copies another way.

### 16.3 An owner number instead of a lock

Two workers can believe they own the same partition for a while: the one
that lost it may be frozen, or cut off from the brokers. A lock file
would need a lease and clocks that agree. Instead, taking a partition
creates the file `<directory>.owner/<n>` with the first `n` that does not
exist, by exclusive creation (`O_EXCL`), which a shared file system makes
atomic for all its clients; `save_checkpoint(owner=n)` refuses to write
if a higher number exists, checking before it writes and again before the
final rename.

This is a fence against a late writer, not mutual exclusion: a worker
frozen between the last check and the rename still writes. That window is
harmless by construction, because a checkpoint carries the position it
corresponds to (16.4): whoever restores it continues from the right
place. A test confirmed it the hard way: with the check disabled, the
frozen-worker test against Kafka still passes its invariants (every label
learned once), because the stale checkpoint only takes the new owner back
to an older, consistent point. The fence saves that redone work and keeps
the newest state; a unit test, not the Kafka test, is what proves it
refuses.

### 16.4 Predictions are published after their checkpoint

The offsets consumed and the predictions made since the last checkpoint
are saved inside the checkpoint (`position`), and the predictions are
produced to Kafka only after it is on the disk. A crash between the two
is repaired by the next owner, which publishes the predictions of the
checkpoint it restores. Publishing first would be simpler and faster, and
wrong: after a crash the same reading would be predicted again by a state
that may have learned other labels, and published with another value.

Kafka transactions were not used. They make the offsets and the produced
messages atomic with each other, but the state of the model is in a file,
outside the transaction; the order "file, then publish, then republish on
restore" gives the same guarantee for a consumer that keeps the last
message of each key, with an idempotent producer and no transaction
coordinator to depend on. The cost is that a prediction reaches the topic
up to a checkpoint interval after it was made (500 messages or 5 seconds).

### 16.5 When no checkpoint can be used

If the newest and the previous checkpoint of a partition are both
damaged, the worker renames them aside and starts the partition from the
beginning of the topics. Stopping would be safer for a model that cannot
be rebuilt from what the brokers still keep; for this example, a worker
that keeps the other partitions served and says what happened in a
counter was preferred. It is one branch in `_restore`: change it there.

### 16.6 Metrics are computed by the worker's own thread

The HTTP thread of the Prometheus client only reads copies. Reading the
sessions from it raced with the loop, and asking the Kafka consumer for
watermarks from it blocked forever (found with a stack dump of a worker
that stopped answering scrapes). The loop now measures lag and levels
itself, every two seconds, and the collector serves the last values.

## 17. Stable release (1.0.0)

**The public API is data, not a list kept by hand.**
`python/tests/api_surface.py` reads every public name, method and
parameter of the installed package and compares it with the record in
`python/tests/data/api_surface.json`. Additions pass; a removal, a rename,
a changed default or a new required parameter fails the test. A list in a
document would be out of date at the first release; the record is
rewritten only by a command that someone has to run on purpose. The same
file writes the reference pages (`docs/api/`) from the docstrings, so the
reference cannot name something that does not exist.

**Results are recorded too.** `python/tests/data/reproducible.txt` holds a
digest of every answer of the 51 learners on one small stream. The policy
promises the same results in every `1.y` release; without the record a
change of results would be noticed only by a user.

**No dataset downloads in the library.** River and CapyMOA ship functions
that fetch Electricity, Covertype and others. FugaxML does not: the file
servers are not ours (OpenML answered 502 on the day this was written),
a download cannot be made reproducible by the library, and reading a file
that the user has is one line. The guide says where each dataset of the
reports comes from.

**Memory: say the bound, and say where there is none.** The
classification trees have a byte limit; the regression trees (FIMTDD,
ORTO, the regression forests, the gradient-boosted trees) and CSMOTE do
not, as in the libraries they follow. A limit for them was not added in
this release: it changes their results and was not asked for. The
defaults of the regression forests reach 2.5 GB on a stream of six
features, which the page states with the measurement.

**Tests on macOS and Windows run after the merge, not on every pull
request.** GitHub's macOS arm64 machines were short during this work (a
job that waits 15 minutes for one is cancelled, which stopped the 0.9.0
release three times), and a pull request should not wait for them. The
first run found a real defect that Linux had hidden: two concurrent
`claim` calls could return the same owner number.

**Bit-identical results across platforms are reported, not promised.**
All 51 digests are the same on Linux x86-64 and macOS arm64, and 50 on
Windows. The difference comes from the system's mathematical functions,
which the library does not control; promising identity would need its own
implementation of them.

**Saved models are promised from 1.0.0 on, not before.** The first draft
of 1.0.0 checked in CI that models pickled by 0.6.0, 0.7.0, 0.8.0 and 0.9.0
gave the same answers. It was removed (2026-12-31): the library had no
users on those releases, and installing four of them on every change made
the CI slow for a promise nobody needed. `compat.py` stays, to be run by
hand against 1.0.0 before a later release.
