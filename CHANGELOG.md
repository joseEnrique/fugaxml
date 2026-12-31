# Changelog

What changed in each version of FugaxML. The newest version is first.
"Unreleased" is what is in the repository and not yet in a release. Each
entry says what a user can now do; the measurements behind it are in
`docs/reports/`, and the reasons in `docs/DECISIONS.md`.

## Unreleased

## 1.0.0 - 2026-12-30

### Added

- A stability policy (`docs/stability.md`): what the public API of the
  Python package, the Rust crate and the npm package is, what a `1.y`
  release may change, how something is retired (a `DeprecationWarning` for
  the rest of the major version, removal only in the next one), and which
  saved models a version reads. The public Python API is recorded in
  `python/tests/data/api_surface.json` (31 modules), and a test fails when
  a name, a method or a parameter is removed, renamed or changes its
  default.
- Saved models: a model or checkpoint saved by 1.0.0 is read by every
  later `1.y` release. Files of releases before 1.0.0 are not covered by
  the promise.
- Complete reference documentation. Every public Python name and method
  has a docstring, and `docs/api/` has one page per module written from
  them; every public item of the Rust crate is documented and a missing
  one fails the build of the documentation. Tests keep both complete.
- The comparison with CapyMOA and River measured again on three synthetic
  and three real datasets (`docs/reports/2026-12-30-benchmarks.md`).
- Guides for moving from River and from CapyMOA
  (`docs/examples/migrating-from-river.md`,
  `docs/examples/migrating-from-capymoa.md`), with both libraries run side
  by side and a table of equivalent names.
- `docs/examples/datasets.md`: the fourteen synthetic generators, drift
  where you want it, and the real datasets of the reports with their
  sources.
- `docs/reproducibility.md`: the same data, parameters and seeds give the
  same answers bit for bit in another process and with another number of
  threads. A test checks it for the 51 learners and compares them with
  recorded digests. On macOS arm64 all 51 give the bits of Linux x86-64;
  on Windows, 50 (`SGDRegressor` differs).
- `docs/memory.md`: what bounds the memory of each learner, with the
  resident memory of every classifier, regressor and anomaly detector over
  two million instances.
- The tests run on macOS and Windows for every push to `main`
  (`.github/workflows/platforms.yml`).
- The JavaScript package builds by name every learner of the Rust core that
  runs in one thread: 22 classifiers (before 12; now also `WeightedkNN`,
  `SAMkNN`, `OnlineAdwinBagging`, `LeveragingBagging`, `OzaBoost`,
  `OnlineSmoothBoost`, `DynamicWeightedMajority`, `CSMOTE`,
  `StreamingGradientBoostedTrees`, `StochasticGradientTree`), 15 regressors
  (before 6), 9 anomaly detectors (before 3), 13 drift detectors (before
  7), and for the first time 4 clusterers (`Clusterer`) and 5 transforms
  (`Stream.transformed`). `Stream.rare` makes one class rare;
  `Prequential.anomaly` and `Prequential.clustering` evaluate detectors
  (area under the ROC curve) and clusterers (SSQ, purity) over a stream,
  also in a worker (`task` in the description). 88 of the 90 results the
  tests compare with the Python API are identical to the last bit. The
  WebAssembly module is 1,508 KiB (490 KiB with gzip; before 837 and 273).
- The playground has two more tasks next to classification and regression,
  anomaly detection and clustering, each with its models, table and chart,
  and a transform that can be put before the models.

### Changed

- JavaScript: in the description of an evaluation for a worker, the stream
  decides whether the learner is a classifier or a regressor (before, the
  learner's name did; `NoChange` is now both).

### Fixed

- `fugaxml.checkpoints.claim`: two workers that claimed the same checkpoint
  at the same moment could receive the same owner number, when a third
  claim removed the file of that number between the two. Seen on macOS (5
  of 800 concurrent claims); a claim now checks that no higher number
  exists before it returns.

## 0.9.0 - 2026-12-27

### Added

- FugaxML runs in browsers and Node.js: `crates/fugaxml-wasm` compiles the
  Rust core to WebAssembly and builds an npm package (`fugaxml`, not yet on
  the registry) with JavaScript bindings and TypeScript definitions. 12
  classifiers, 6 regressors, 3 anomaly detectors, 7 drift detectors and 11
  generators are built by name (`new Classifier("HoeffdingTree", schema,
  {grace_period: 50})`); `Stream.drift` joins two streams with a concept
  drift, `Stream.fromCsv` and `Stream.fromArrays` read your rows, and
  `Prequential` evaluates in slices. `EvaluationWorker` runs an evaluation
  in a Web Worker (a worker thread in Node.js). The same stream and
  parameters give the results of the Python API. Guide:
  `docs/javascript.md`.
- A playground in the documentation (`docs/playground.md`): choose a
  stream or load a CSV file, put a concept drift in it, choose models and
  their parameters, and compare them as they learn, in the page.
- `TorchLearner` takes partial labels: a multi-label target may hold -1
  for the labels that are not known. They give no loss and no gradient,
  and a step averages over the known ones. The default binary
  cross-entropy and `FocalLoss` are masked; a loss of your own only has to
  return one value per label.
- `AdaptiveFocalLoss` is back in `fugaxml.deep`, for use with
  `OnlineThresholds`: at a threshold of 0.5 it predicts too many
  positives, and thresholds learned per label correct that. Its rates now
  follow only the known targets.
- `TorchLearner.predict_batch(X)` and `predict_proba_batch(X)`: the
  predictions for the rows of an array, in blocks. Evaluation with
  `batch_size` uses them.
- `TorchLearner(normalize_targets=True)` for regression: the module is
  trained on standardised targets and predictions come back in the units
  of the target.
- `TorchLearner(mixed_precision=True)`: half precision with gradient
  scaling on a GPU. It does nothing on a CPU.
- `fugaxml.evaluation.MultiLabelProbabilisticEvaluator`: ROC AUC, PR AUC,
  Brier score, log loss and calibration error of a multi-label learner,
  per label and averaged over the labels.
- `fugaxml.evaluation.continual_metrics`: average accuracy, backward and
  forward transfer, forgetting, learning accuracy (plasticity) and
  intransigence from the matrix of scores per task.
- Measurements on two GPUs, of the losses with learned thresholds, of
  partial labels, target normalisation and forgetting:
  `docs/reports/2026-12-27-deep-learning-0.9.md`.
- Streams over tables: `PandasStream`, `PolarsStream`, `ArrowStream` (a
  table, a record batch, or a reader of batches) and `ParquetStream` (a
  file read in batches, larger than memory). The same data gives the same
  instances through any of them. The schema is given, or read from the
  data by naming the target column.
- `AsyncIterableStream`: a stream over an asynchronous source, for
  `async for`.
- One rule for categories that the schema does not declare, in every
  source and transform: they are missing values (`unknown="missing"`) or
  an error (`unknown="error"`) when read, and `Imputer`, `OneHotEncoder`
  and `FeatureHasher` treat them as missing.
- Transforms: `RobustScaler` (median and quartiles of a window),
  `MinMaxScaler`, `RollingVariance`, `RollingQuantiles`, `FeatureHasher`
  (the hashing trick, with the hash and columns of scikit-learn's),
  `VarianceThreshold` and `SelectKBest` (incremental feature selection:
  columns left out become missing values; in a `Pipeline` it learns from
  the labels as they arrive).
- `fugaxml.adapters`: `RiverClassifier`, `RiverRegressor`,
  `RiverAnomalyDetector`, `SKLearnClassifier`, `SKLearnRegressor` (any
  estimator with `partial_fit`), `PySADDetector` and `PyODDetector` (a
  batch detector refitted on a window). A model of those libraries runs
  in FugaxML's pipelines, evaluation and alert stages.
- Guides: `docs/examples/data-sources.md`, `feature-engineering.md` and
  `adapters.md`. Measurements:
  `docs/reports/2026-12-27-data-integration.md`.

- Checkpoints survive failures. A session checkpoint and every model file
  are written to a temporary place, flushed to the disk and renamed: a
  crash while saving leaves the previous one. A session checkpoint carries
  a manifest with a hash of each file; if it is damaged, `from_checkpoint`
  restores the previous checkpoint (kept as `directory.old`), warns, and
  says why in `session.recovered`. `fugaxml.checkpoints.verify(directory)`
  and `python -m fugaxml.checkpoints DIR...` check a checkpoint without
  loading it. Guide: `docs/examples/checkpoints.md`.
- `fugaxml.checkpoints.claim(directory)` and `save_checkpoint(...,
  owner=n)`: a worker that lost its work to another without noticing
  cannot write its checkpoint over the new owner's (`StaleOwner`).
- The Kafka example publishes its predictions to a third topic after the
  checkpoint that holds them, keyed by reading: a prediction published
  again after a crash has the same value. It shares its state folder with
  workers on other machines, carries on when a broker goes away, falls
  back to the previous checkpoint or to the topics when one is damaged,
  stops cleanly on SIGTERM, and serves Prometheus metrics (lag, checkpoint
  age, recoveries). `python/examples/kafka_cluster.sh` starts three
  brokers to try it.
- `deploy/kubernetes` (image and manifests for three replicas on a shared
  volume) and `deploy/grafana` (a dashboard for the worker's metrics).

### Changed

- `save_checkpoint` of a session keeps the previous checkpoint as
  `directory.old`, so a state folder uses twice the disk;
  `keep_previous=False` gives the earlier behaviour. Saving also waits for
  the disk now: 36 ms instead of 30 for a session with 5,000 readings
  waiting, 7 ms instead of 2 with 500.
- Session checkpoints are format 2. This version reads the checkpoints of
  0.8.0; 0.8.0 refuses those of this version, by their number. Keep the
  last checkpoint of 0.8.0 if you may go back.
- `FoundationAutoML.save_checkpoint` replaces its folder in one step, as
  sessions do: files that an earlier checkpoint left in it and the new one
  does not write are gone.
- The format of a `TorchLearner` checkpoint is 2 (it holds the target
  statistics and the gradient scaler). A checkpoint of 0.8 still loads and
  continues with the same predictions; an older FugaxML refuses a new one
  with a message.
- `Imputer` now also replaces, in a nominal column, a value that is not
  one of the categories of the schema (before, only NaN).

## 0.8.0 - 2026-12-23

### Added

- `fugaxml.alerts`: from anomaly scores to alerts. Calibrators that put
  the score of any detector between 0 and 1 (`ConformalScoreCalibrator`,
  `RollingQuantileCalibrator`, `GaussianTailCalibrator`,
  `AnomalyLikelihood`, `SPOTProbabilityCalibrator`), thresholds
  (`StaticThreshold`, `QuantileThreshold`, `AdaptiveThreshold`,
  `DynamicThreshold`) and rules on runs of alerts (`Hysteresis`,
  `ConsecutiveAnomalies`, `AlertCooldown`). The state of every stage is in
  the Rust core and is saved with `pickle`.
- Anomaly pipelines with `|`: `StandardScaler(schema) |
  RobustRandomCutForest(schema) | ConformalScoreCalibrator() |
  QuantileThreshold(0.995)` is one model whose `update(instance)` returns
  the score, the calibrated value and whether it is an alert. A pipeline
  is also a detector, so it can be evaluated and saved as one.
- `AnomalyEnsemble` (mean, maximum or median of calibrated detectors) and
  `DriftAdaptiveDetector` (a detector replaced when its scores change).
- `incident_metrics`: incidents detected, detection delay and false
  alarms of a run of alerts against a labelled stream.
- Guide `docs/examples/anomaly-alerts.md`; measurements and what did not
  work in `docs/reports/2026-12-23-anomaly-alerts.md`.

### Removed

- `fugaxml.deep.AdaptiveFocalLoss`, added in 0.7.0. `FocalLoss` stays.

## 0.7.1 - 2026-12-23

Not published on its own: these changes were first released in 0.8.0.

### Fixed

- An infinite feature value is refused by every classifier, regressor and
  multi-label wrapper, in every call that takes features (`ValueError`
  naming the row and the feature; the model is left as it was). Before, it
  was computed with: one such value left `SGDRegressor` and
  `PassiveAggressiveRegressor` answering NaN for good, took the linear
  classifiers to chance and spoiled the distances of the nearest-neighbour
  learners. NaN is still a missing value.
- An error raised by the `on_metric` callback of `DelayedLabels` no longer
  reaches `predict` or `label`, where it lost the observation in hand
  (predicted and never remembered, or taken out of the queue and never
  learned). It is counted in `metric_errors` and the first one is shown
  as a warning.
- `DelayedLabels.from_checkpoint` refuses a learner built for other data
  than the session (another number of features, classes or kind of
  target) instead of failing at the first label, and says that a file is
  damaged or incomplete (`ValueError`) instead of passing on the error of
  pickle.
- `HalfSpaceTrees` refuses an `anomaly_threshold` outside 0 to 1, the
  range MOA gives it; before, any finite number was taken and the scores
  left their range.

### Changed

- CI installs the built wheel alone, with the oldest Python and NumPy the
  package declares (3.9, 1.22) and with the newest, and uses it from
  outside the source tree; every module must import with NumPy as the only
  other package. It also saves every model with the previous release and
  reads them with this one: the answers must be the same to the last bit.

## 0.7.0 - 2026-12-23

### Added

- Final experiment (`docs/reports/final/experiment.py`): 20 simulated
  machines with rare failures, a drift at a known time, late, missing and
  repeated labels and one restart, through a pipeline inside a
  `DelayedLabels` session; a small version runs with the tests. Report:
  `docs/reports/2026-12-22-final-experiment.md`.
- The comparison with CapyMOA and River (`benchmarks/compare.py`) gained
  two block protocols, kept apart: blocks learned right after they are
  predicted, and blocks learned 4 blocks later. River now runs 3
  repetitions, and the summary has a table of the spread of every run.
- `docs/capabilities.md`: what each learner supports (missing values, new
  categories, weights, blocks, late labels, persistence) and what each
  optional family needs, printed by a script that runs every learner and
  kept true by a test.
- `DelayedLabels(on_metric=...)`: a callback told, as they happen, the
  time of each prediction and training, the delay of each label, and the
  counts of predictions, labels, expirations, duplicates, drifts, model
  changes and checkpoints, never with a key. `gauges()` gives the levels
  (waiting observations and their memory, label coverage). Example
  exporter for Prometheus in `python/examples/prometheus_metrics.py`
  (optional dependency); guide `docs/examples/monitoring.md`. Without a
  callback the session costs what it did.
- `fugaxml.deep.TorchLearner`: any `torch.nn.Module` as an online learner,
  with the optimiser and the loss of your choice, micro-batches
  (`update_every`), optional replay, `input_shape` for recurrent and
  convolutional modules, and checkpoints that resume in the middle of a
  micro-batch. `FocalLoss` and `AdaptiveFocalLoss` for rare labels.
  Example `python/examples/lstm_per_machine.py`; guide
  `docs/examples/deep-learning.md`; comparison of the losses in
  `docs/reports/2026-12-22-deep-learning.md`. PyTorch stays optional.
- `ProbabilisticEvaluator` and `ProbabilisticWindowedEvaluator`: ROC AUC
  and PR-AUC of the probabilities, Brier score, log loss, expected
  calibration error and the calibration table, for a binary target;
  cumulative in fixed memory, or exact over a window.
- `AdaptiveInterval(regressor, coverage=0.9)`: prediction intervals around
  any regressor from its recent errors, adapted online to keep the
  coverage through changes; with late labels the interval given at
  prediction time is the one judged.
- `FoundationAutoML(..., metric=)` for multi-label schemas: `"hamming"`,
  `"macro_f1"` or a cost function.
- Multi-label targets may hold -1 for labels that are not known: the
  evaluators do not count them and `BinaryRelevance` and
  `OnlineThresholds` learn from the rest. `DelayedLabels.label` accepts a
  target in parts, so each label is used when it is confirmed
  (`partial_labels`).
- Guide `docs/examples/probabilities-and-intervals.md`, report
  `2026-12-22-probabilistic-metrics.md`.

- `load_timestral`: Mistral AI's Timestral models as encoders and frozen
  forecasters (report `2026-12-21-foundation-timestral.md`).
- `statistics=k` in `OnlineTransferLearner`, `OnlineAdapterLearner` and
  `DriftAwareFoundationLearner`: the mean, deviation, minimum and maximum
  of `k` pieces of each variable reach the classifier or the head, for
  tasks where the level of the values matters and the models' scaling
  removes it (guide `foundation.md`, report
  `2026-12-21-foundation-statistics.md`).
- `predict_with_context(instance)` and `train(instance, context=...)`, an
  optional way for a learner to get back, with the label, what it computed
  when it predicted. `DelayedLabels` and `prequential_evaluation` use it;
  `OnlineThresholds` and `FoundationAutoML` implement it (guide
  `evaluation-protocols.md`).
- `max_windows` in the anomaly evaluators limits the rows kept in
  `result_windows`; `DelayedLabels.train_errors`.
- `fugaxml.preprocessing`: incremental transforms (`Imputer`,
  `StandardScaler`, `OneHotEncoder`, `Select`, `Chain`, `Union`) and
  `Pipeline(schema, transforms..., learner)`, a learner that updates its
  transforms once per event and trains on the representation computed
  when the event was first seen, also with late labels (example page
  `docs/examples/pipelines.md`, report
  `2026-12-22-pipelines.md`).
- `EntityFeatures`: lags, differences, moving means, exponentially
  weighted means and the time since the last reading, per entity, with a
  limit of entities, expiry after a silence and a defined treatment of
  readings that arrive out of order.
- `fugaxml.stream.CSVChunkStream`: a CSV file read in chunks with a
  declared schema (classification or regression), in bounded memory.
  `IterableStream`: a stream over any iterable of instances, pairs or
  chunks, read once.
- `DelayedLabels.save_checkpoint(directory, position=)` and
  `DelayedLabels.from_checkpoint(directory)`: a session is saved with its
  learner, waiting observations, metrics, counters and clock, and continues
  in this process or another exactly as if it had not stopped. A session
  can also be pickled. The classification evaluators can now be pickled.
- `DelayedLabels(..., deduplicate=N, hold_labels=N)`: messages delivered
  twice are recognised, and a label that arrives before its observation
  waits for it. Counters `duplicates`, `duplicate_labels`, `held`;
  `watermark`.
- `position` and `seek(position)` in the in-memory streams,
  `IterableStream` and `CSVChunkStream`.
- An example worker for two Kafka topics (readings and labels) with one
  session per partition, checkpoints that hold their offsets, recovery and
  rebalancing: `python/examples/kafka_delayed_labels.py`, guide
  `docs/streaming-kafka.md`, report `2026-12-22-session.md`. Kafka is not
  a dependency.
- `prequential_evaluation(..., on_window=, max_windows=)`: the windowed
  metrics handed over as they are computed, and a limit on the rows kept.
  `max_windows` in `RegressionEvaluator` and `RegressionWindowedEvaluator`.

### Fixed

- `ShrubsRegressor` (and the batch tree it is made of) ended the process
  on some inputs with missing values: two NaN next to each other in the
  sorted values gave a NaN threshold and a recursion without end. A cut
  now needs a number on its left; a missing value still goes right.
- `prequential_evaluation` and `prequential_evaluation_anomaly` with
  `optimise=True` ignored `predict`, `train` or `score_instance` redefined
  in a subclass of a library learner. They now call them, and both routes
  give the same result. The library's learners keep the fast loop.
- `DelayedLabels.label` consumed the waiting observation when the label was
  invalid (a class outside the schema), so the correction was lost, and
  truncated `0.9` to class 0. Labels are now validated first and an
  invalid one raises `ValueError` and changes nothing. Non-finite
  regression targets are rejected.
- `OnlineThresholds` under `DelayedLabels`, or evaluated in blocks, counted
  the probabilities of the model at the time of the label instead of those
  given at the prediction.
- `FoundationAutoML` under `DelayedLabels`, or evaluated in blocks, scored
  its candidates on predictions made after learning other labels, and
  could credit a new candidate with a prediction it never made.
- `AnomalyDetectionWindowedEvaluator` kept every label and score of the
  stream. It now keeps the last `window_size`.

- `FoundationAutoML.save_checkpoint` chose `save(path)` for a candidate of
  the library's classifiers, whose class has no `load`, so the checkpoint
  could not be restored. Such a candidate is now pickled.

### Changed

- `RobustRandomCutForest`, `StreamingIsolationForest` and `StreamRHF` take
  `number_of_jobs` (default: one thread). The block route then runs the
  trees on several threads, with the same scores: on 4 cores, 194 to 68,
  65 to 25 and 536 to 169 microseconds per instance.
- `KNN` and `KNNRegressor` keep the range of each feature of the window
  instead of scanning it at every prediction; same predictions, 10 to 17 %
  less time on the measured case.
- `HalfSpaceTrees`, `Loda`, `RSHash`, `RobustRandomCutForest` and
  `StreamingIsolationForest` are faster, with scores that are bit for bit the same as before (report
  `2026-12-22-anomaly-speed.md`). `score_then_train(instance)` on every
  anomaly detector scores and learns in one call that shares their common
  work; `prequential_evaluation_anomaly` already takes that route.

- `DelayedLabels.label` raises `ValueError` for `True`/`False` and for text
  as a class index, which were converted before.
- `result_windows` of an evaluator built with `max_windows` is a `deque`.
- The Python loop of `prequential_evaluation` for regression updates the
  metrics instance by instance and no longer holds every prediction and
  target in lists; the results are the same.

## 0.6.0 - 2026-12-21

### Added

- `fugaxml.multilabel.OnlineThresholds(learner)`: one decision threshold
  per label, learned on the stream, for any multi-label learner with
  `predict_proba`. It raises macro-F1 on rare labels and lowers exact
  match (guide `multi-label.md`, report `2026-12-11-multilabel.md`).
- Variables of different lengths in one window: `variates=[96, 24]` in
  `FoundationModel.embed` and the foundation learners, each on its own
  with any model or jointly with Chronos-2 and Chronos-3.
- `LoRA(mixing_layers=True)`: adapters also in the layers of Chronos-2 and
  Chronos-3 in which the variables attend to each other.
- `OnlineForecaster.ready`: whether there is an observation in the context
  to forecast from.
- Example pages with their output: several labels per instance, sensors
  at different rates, readings at irregular times (`docs/examples`).

### Changed

- `rolling_origin_evaluation(..., timestamps=...)` no longer stops when a
  silence longer than the context leaves the forecaster without
  observations: it skips those origins and returns how many in
  `skipped_origins`.

## 0.5.0 - 2026-12-11

### Changed

- Faster, with the same results: the loop over the labels of
  `BinaryRelevance`, `ClassifierChain` and `EnsembleOfChains`, the
  multi-label and regression metrics, the multi-label ARFF and CSV
  readers and evaluation in blocks (`batch_size=n`) of the library's
  classifiers and regressors now run in the Rust core (report
  `2026-12-11-rust-core.md`). `RegressionEvaluator.update_many(y, y_pred)`
  takes arrays.
- With `store_predictions=True` and `batch_size` above 1, predictions made
  before any training are stored as class 0, not `None`, as they already
  were with `batch_size=1`.

### Added

- Several variables per window in the foundation learners: `variates=n` in
  `FoundationModel.embed`, `OnlineTransferLearner`, `OnlineAdapterLearner`
  and `DriftAwareFoundationLearner`. With `joint=True`, Chronos-2 and
  Chronos-3 encode the variables together.
- `rolling_origin_evaluation(..., timestamps=...)`: rolling-origin
  evaluation of a forecaster on observations made at irregular times.
- `fugaxml.multilabel.EnsembleOfChains`: several classifier chains with
  random label orders and online bagging.
- `load_text_encoder`: three more tested encoders
  (paraphrase-multilingual-MiniLM-L12-v2, bge-small-en-v1.5, e5-small-v2),
  `pooling=`, and long texts read in pieces with `chunks=n`.
- Reports: text encoders compared, long texts and multi-label text
  (GoEmotions); several variables per window (PTB-XL and two UEA datasets),
  forecasts from irregularly sampled observations, ensembles of chains.

## 0.4.0 - 2026-12-10

### Added

- Tabular foundation models (TabICL, TabPFN) as online learners:
  `OnlineInContextLearner`, for classification and for regression with a
  drift detector.
- Forecasting a series as it arrives: `OnlineForecaster`, frozen or adapted
  online with LoRA, with several variables, covariates (past-only and known
  ahead), missing values, observations at irregular times (`frequency`,
  timestamps) and a checkpoint; `rolling_origin_evaluation`.
- Forecast adaptation for models that bring their own loss:
  `FoundationModel.from_torch(..., forecast_loss=...)`, used by
  `load_timesfm`.
- Loaders `load_timesfm`, `load_moment` and `load_text_encoder`; a custom
  model can forecast (`from_torch(..., forecast=...)`); every model lists
  what it can do in `capabilities`.
- `FoundationAutoML`: chooses among configurations on the stream within
  budgets of time, memory and number of candidates, with a checkpoint.
- Multi-label classification: `MultiLabelSchema`, `MultiLabelInstance`,
  `MultiLabelNumpyStream`, `MultiLabelEvaluator`, the foundation learners
  with a multi-label schema, `BinaryRelevance`, `ClassifierChain` and
  `multilabel_stream_from_file` (ARFF and CSV).
- Evaluation protocols: `prequential_evaluation(..., batch_size=...)`
  (blocks), and `DelayedLabels` for labels that arrive late, out of order
  or never, with delays counted in predictions or in time (`max_delay`).
- Full checkpoints of the foundation learners (`save_checkpoint`,
  `from_checkpoint`): a resumed run equals an uninterrupted one, bit for
  bit on CPU.
- Missing values in embeddings: `missing="mask"` and `"ffill"` in `embed`
  and in the learners.
- Drift action `"shrink_head"` for `DriftAwareFoundationLearner` (off by
  default).
- Guides with examples that are run as written: forecasting, checkpoints,
  AutoML for foundation models, evaluation protocols, multi-label, tabular
  models; one example page per task.

### Changed

- At a drift, `"boost_learning_rate"` raises the learning rate of the head
  only. Raising the adapters' rate too made Chronos-3 unstable.
- The release workflow publishes only after the whole test suite passes
  with PyTorch and after each wheel it can execute is installed and run on
  a clean machine of its platform.

### Fixed

- Online adaptation of Chronos-3 after a drift could diverge.

## 0.3.0 - 2026-12-09

### Added

- Chronos-Bolt, Chronos-2 and Chronos-3 on the PyTorch backend, and the
  mini and small sizes of Chronos-T5 and Chronos-Bolt: embeddings, quantile
  forecasts (`forecast_quantiles`, for every model) and LoRA adaptation.
- `FoundationModel.from_torch`: any PyTorch encoder works with every
  foundation learner; guide with recipes for TimesFM, MOMENT and PatchTST.
- Against forgetting: distillation, prioritised replay, Elastic Weight
  Consolidation, and one set of adapter weights per concept on recurring
  streams; a drift signal from the embeddings that needs no labels.
- The head's learning rate is set from the scale of the embeddings when
  none is given.
- Reports: the eleven supported models on GPU, the learners on five real
  UCR datasets, forgetting.

### Fixed

- Every model is loaded in float32; Chronos-3 could not be adapted on CUDA.

## 0.2.0 - 2026-12-08

### Added

- `fugaxml.foundation`: a pretrained Chronos-T5 encoder as a feature
  extractor for any online model (`FoundationModel`,
  `OnlineTransferLearner`), online adaptation with LoRA and replay
  (`OnlineAdapterLearner`) and adaptation driven by a drift detector
  (`DriftAwareFoundationLearner`). It runs on PyTorch with
  `pip install "fugaxml[foundation]"`, or on a built-in Rust backend.
- The `fugaxml` crate is published on crates.io.

## 0.1.0 - 2026-12-01

First release: a Rust core with a Python API compatible with CapyMOA's.

- Classification: Hoeffding trees and their variants, ensembles (Adaptive
  Random Forest, Streaming Random Patches, bagging and boosting families),
  Naive Bayes, nearest neighbours, linear models.
- Regression: FIMT-DD, ORTO, Adaptive Random Forest, SOKNL, gradient
  boosted trees, nearest neighbours, linear models.
- Drift detectors on a model's errors (ADWIN, DDM, Page-Hinkley and
  others) and on the inputs (Kolmogorov-Smirnov, PSI, MMD and others).
- Anomaly detection (Half-Space Trees, isolation forests, Loda and others)
  and clustering (CluStream, DenStream, ClusTree).
- AutoML: AutoClass, successive halving, bandits, adaptive model selection,
  for classification and regression.
- Synthetic and drifting streams, ARFF and CSV readers, NumPy streams,
  prequential evaluation; every model can be saved and loaded.
- Wheels for Linux, macOS and Windows.
