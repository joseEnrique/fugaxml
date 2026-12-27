# What each learner supports

The tables below are printed by `docs/reports/capabilities/probe.py`,
which runs every learner on a small stream: a cell is the result of a run,
not a declaration. A test (`python/tests/test_capabilities.py`) fails when
this page and the script disagree.

## How to read a column

| Column | What was run | Answers |
|---|---|---|
| Missing values | 10 % of the numeric values are NaN | `yes`: it runs and its last 50 answers are numbers; `no (Error)`: it raises |
| New category | after 200 instances, a nominal value the schema does not declare | `no (ValueError)`: refused with a message; `read as a number`: the detector has no notion of category |
| Weights in `train` | does `train` take a weight | `native only`: `learner.native.learn_one(x, y, weight)` does, `train(instance)` does not |
| Blocks | `prequential_evaluation(stream, learner, batch_size=64)`: predict a block, then learn it | `yes` |
| Late labels | a `DelayedLabels` session, labels 30 instances after the prediction | `yes`; `no labels`: the detector learns without them |
| Persistence | pickled after 200 instances; the copy and the original must then predict the same for 100 more | `yes` |

In short: every classifier and regressor accepts missing values, refuses
an undeclared category, works in blocks and with late labels, and
continues identically after being saved. The anomaly detectors, except
Half-Space Trees, refuse missing values: put an `Imputer` in front
(`fugaxml.preprocessing`). A weight per instance exists in the Rust core
and in the native objects, not in `train(instance)`.
### Classifiers

| Learner | Missing values | New category | Weights in `train` | Blocks | Late labels | Persistence |
|---|---|---|---|---|---|---|
| `NaiveBayes` | yes | no (ValueError) | native only | yes | yes | yes |
| `HoeffdingTree` | yes | no (ValueError) | native only | yes | yes | yes |
| `OnlineBagging` | yes | no (ValueError) | native only | yes | yes | yes |
| `AdaptiveRandomForestClassifier` | yes | no (ValueError) | native only | yes | yes | yes |
| `StreamingRandomPatches` | yes | no (ValueError) | native only | yes | yes | yes |
| `SGDClassifier` | yes | no (ValueError) | native only | yes | yes | yes |
| `PassiveAggressiveClassifier` | yes | no (ValueError) | native only | yes | yes | yes |
| `EFDT` | yes | no (ValueError) | native only | yes | yes | yes |
| `HoeffdingAdaptiveTree` | yes | no (ValueError) | native only | yes | yes | yes |
| `StochasticGradientTree` | yes | no (ValueError) | native only | yes | yes | yes |
| `StreamingGradientBoostedTrees` | yes | no (ValueError) | native only | yes | yes | yes |
| `MajorityClass` | yes | no (ValueError) | native only | yes | yes | yes |
| `NoChange` | yes | no (ValueError) | native only | yes | yes | yes |
| `KNN` | yes | no (ValueError) | native only | yes | yes | yes |
| `WeightedkNN` | yes | no (ValueError) | native only | yes | yes | yes |
| `SAMkNN` | yes | no (ValueError) | native only | yes | yes | yes |
| `OnlineAdwinBagging` | yes | no (ValueError) | native only | yes | yes | yes |
| `LeveragingBagging` | yes | no (ValueError) | native only | yes | yes | yes |
| `OzaBoost` | yes | no (ValueError) | native only | yes | yes | yes |
| `DynamicWeightedMajority` | yes | no (ValueError) | native only | yes | yes | yes |
| `OnlineSmoothBoost` | yes | no (ValueError) | native only | yes | yes | yes |
| `CSMOTE` | yes | no (ValueError) | native only | yes | yes | yes |

### Regressors

| Learner | Missing values | New category | Weights in `train` | Blocks | Late labels | Persistence |
|---|---|---|---|---|---|---|
| `TargetMean` | yes | no (ValueError) | native only | yes | yes | yes |
| `FadingTargetMean` | yes | no (ValueError) | native only | yes | yes | yes |
| `NoChange` | yes | no (ValueError) | native only | yes | yes | yes |
| `KNNRegressor` | yes | no (ValueError) | native only | yes | yes | yes |
| `SGDRegressor` | yes | no (ValueError) | native only | yes | yes | yes |
| `PassiveAggressiveRegressor` | yes | no (ValueError) | native only | yes | yes | yes |
| `FIMTDD` | yes | no (ValueError) | native only | yes | yes | yes |
| `ORTO` | yes | no (ValueError) | native only | yes | yes | yes |
| `ARFFIMTDD` | yes | no (ValueError) | native only | yes | yes | yes |
| `AdaptiveRandomForestRegressor` | yes | no (ValueError) | native only | yes | yes | yes |
| `StochasticGradientTree` | yes | no (ValueError) | native only | yes | yes | yes |
| `StreamingGradientBoostedRegression` | yes | no (ValueError) | native only | yes | yes | yes |
| `SOKNLBT` | yes | no (ValueError) | native only | yes | yes | yes |
| `SOKNL` | yes | no (ValueError) | native only | yes | yes | yes |
| `ShrubsRegressor` | yes | no (ValueError) | native only | yes | yes | yes |
| `AdaptiveInterval` | yes | no (ValueError) | no | yes | yes | yes |

### Multi-label

| Learner | Missing values | New category | Weights in `train` | Blocks | Late labels | Persistence |
|---|---|---|---|---|---|---|
| `BinaryRelevance` | yes | no (ValueError) | no | yes | yes | yes |
| `ClassifierChain` | yes | no (ValueError) | no | yes | yes | yes |
| `EnsembleOfChains` | yes | no (ValueError) | no | yes | yes | yes |
| `OnlineThresholds` | yes | no (ValueError) | no | yes | yes | yes |

### Anomaly detectors

| Learner | Missing values | New category | Weights in `train` | Blocks | Late labels | Persistence |
|---|---|---|---|---|---|---|
| `HalfSpaceTrees` | yes | read as a number | no | yes | no labels | yes |
| `OnlineIsolationForest` | no (ValueError) | read as a number | no | yes | no labels | yes |
| `StreamingIsolationForest` | no (ValueError) | read as a number | no | yes | no labels | yes |
| `RSHash` | no (ValueError) | read as a number | no | yes | no labels | yes |
| `Loda` | no (ValueError) | read as a number | no | yes | no labels | yes |
| `RobustRandomCutForest` | no (ValueError) | read as a number | no | yes | no labels | yes |
| `StreamRHF` | no (ValueError) | read as a number | no | yes | no labels | yes |
| `IForestASD` | no (ValueError) | read as a number | no | yes | no labels | yes |
| `AdaptiveIsolationForest` | no (ValueError) | read as a number | no | yes | no labels | yes |

### Alert stages

The calibrators, thresholds and rules of `fugaxml.alerts` read scores, not
instances, so the columns above do not apply to them. What was run
(`python/tests/test_alerts.py`): each one, and a pipeline, an ensemble and
a drift-adaptive detector built with them, continues with the same
answers after being pickled in the middle of a stream; a NaN score gives
0 and is not learned; an infinite score is answered and not learned. A
pipeline accepts what its detector accepts.

## Families that need something installed

FugaxML itself needs NumPy only. These are not in the tables above
because they need a model or a package that the probe does not download.

| Family | Needs | Limits to know |
|---|---|---|
| `fugaxml.foundation` with the built-in backend (Chronos embeddings, forecasting) | the model files, downloaded on first use | the encoder is frozen: only the model on top learns |
| `OnlineAdapterLearner`, `DriftAwareFoundationLearner`, forecast adaptation | `pip install torch` and `chronos-forecasting` (the `foundation` extra) | checkpoints are pickles; one thread per learner |
| `fugaxml.deep.TorchLearner` (a PyTorch module of your own, see [the guide](examples/deep-learning.md)) | `pip install torch` | a module that cannot be pickled is passed again to `from_checkpoint`; mixed precision acts on a GPU only; tested on two NVIDIA cards, no other accelerator |
| `PandasStream`, `PolarsStream`, `ArrowStream`, `ParquetStream` (see [the guide](examples/data-sources.md)) | `pandas`, `polars` or `pyarrow` | dates, lists and nested columns are not converted; a frame is encoded in memory, a Parquet file in batches |
| `fugaxml.adapters` (River, scikit-learn, PySAD, PyOD models; see [the guide](examples/adapters.md)) | the library of the model | the model runs at its own speed, in Python; saved with `pickle` if the model can be; one way, into FugaxML |
| The JavaScript package and the playground (`crates/fugaxml-wasm`, see [the guide](javascript.md)) | Rust's `wasm32-unknown-unknown` target and `wasm-bindgen-cli` to build it; Node.js 18 or a browser to run it | a part of the library; one thread; no saving of models |
| `OnlineInContextLearner` | `pip install tabicl` (the `tabular` extra) | it refits on a window of recent instances |
| TimesFM, MOMENT, Timestral and text encoder loaders | each model's own package, see [custom models](foundation-custom-models.md) | licences are accepted by you |
| Comparisons with CapyMOA and River (tests and benchmarks) | `capymoa` (a JDK), `river` | not needed to use FugaxML |
| Kafka example, its image and manifests (`deploy/`) | `confluent-kafka` and a broker; `prometheus-client` for the metrics | an example, not an API; the manifests were validated but not run on a cluster |
| Checkpoints shared by several workers (`fugaxml.checkpoints.claim`) | a file system with atomic exclusive creation | a fence against late writers, not a lock; not tested on NFS |
| Prometheus example | `prometheus-client` | an example, not an API |

## General limits

- A schema is fixed: the number of features, the categories of a nominal
  feature and the classes are declared before the first instance.
- NaN means missing. An infinite value is refused by every classifier,
  regressor and multi-label wrapper, and by every anomaly detector but
  `HalfSpaceTrees`, with a `ValueError`, and the model stays as it was:
  replace it with NaN, or with a number, before. `HalfSpaceTrees` only
  compares values with its cuts, so it places an infinite value in the
  outermost region, as it does any value beyond the range it expects.
- `DelayedLabels` holds at most `max_pending` observations; older ones
  expire and their labels are then ignored.
- Saved models are read by the version that wrote them (the format has a
  version number and a newer or older file is refused with a message).
- Clustering has no labels and is evaluated apart
  ([clustering](examples/clustering.md)); it is not in the tables.
