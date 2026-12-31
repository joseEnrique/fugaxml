# Reports and comparison results against CapyMOA

Everything measured outside the formal benchmarks (`benchmarks/results/`) is
kept here so it can be consulted later.

| File | Contents |
|---|---|
| `2026-11-28-detectors.md` | Drift detectors: SEED, OPTWIN, STUDD and data-based detectors (KS, PSI, MMD, ...). Comparison with CapyMOA per detector. |
| `2026-11-28-anomaly.md` | Anomaly detectors (8 forests/projections). AUC against CapyMOA with 5 seeds, score scale, use of the label, speed. |
| `2026-11-28-anomaly-tables.md` | Full tables of the anomaly comparison. |
| `2026-11-28-regtree.md` | Regression trees: FIMTDD, ORTO, ARFFIMTDD, regression forest. |
| `2026-11-28-knn.md` | WeightedkNN, SAMkNN, CSMOTE. |
| `2026-11-29-below-capymoa.md` | Investigation of the cases where we were below CapyMOA, and its outcome. |
| `2026-11-29-cluster.md` | Clustering: CluStream (with and without k-means), DenStream+DBSCAN, ClusTree. Comparison with CapyMOA (SSQ, purity, ARI, number of clusters). |
| `cluster/` | Raw data of the clustering comparison (`cluster_raw.csv`, 32,850 rows), summary, tables and scripts to regenerate them (see its README). |
| `2026-11-29-generators.md` | Synthetic stream generators (14) and drifting streams: statistical equivalence with CapyMOA. |
| `generators/` | Raw data of that comparison, drift curves, speed and scripts (see its README). |
| `2026-11-29-boosting.md` | StochasticGradientTree (classification and regression) and StreamingGradientBoosted (classification and regression) against CapyMOA. |
| `boosting/` | Raw data, summaries and scripts of that comparison (see its README). |
| `2026-11-29-regressors.md` | SOKNLBT, SOKNL and ShrubsRegressor against CapyMOA. |
| `regressors/` | Raw data and scripts of that comparison. |
| `2026-11-30-automl.md` | AutoML (AutoClass, BanditClassifier, SuccessiveHalvingClassifier): experiments from the CapyMOA notebook repeated with both libraries. |
| `automl/` | Raw data, drifting streams used and scripts (see its README). |
| `2026-11-30-automl-adaptive.md` | AdaptiveModelSelection (own drift-aware selector that evaluates every candidate and can vote) and AutoML for regression (SuccessiveHalving, Bandit, AdaptiveModelSelection); compared with CapyMOA's three methods and with the best single candidate. |
| `automl-adaptive/` | Raw data, streams, scripts and `summary.md` of that report. |
| `2026-12-08-foundation.md` | Foundation models: Chronos-T5 on Candle checked against PyTorch, online transfer learning on four drifting streams, embedding latency against PyTorch. |
| `2026-12-09-foundation-adaptation.md` | Foundation models: online LoRA, replay buffers and drift-aware adaptation policies on the same streams; forgetting with and without replay. |
| `2026-12-09-foundation-gpu.md` | Foundation models on GPU (RTX 4060 and RTX 2070): parity with CPU for embeddings, accuracy and checkpoints; latency of embedding and of training steps. |
| `2026-12-09-foundation-real-data.md` | Foundation models on five real datasets of the UCR archive, three seeds: stationary streams and an injected label swap, against an Adaptive Random Forest on the raw series. |
| `2026-12-10-foundation-tabular.md` | Tabular foundation models (TabICL, TabPFN v2) as online in-context learners on Electricity, Covertype and SEA, against a Hoeffding Tree and an Adaptive Random Forest: accuracy, context choices, drift detection, time. |
| `2026-12-10-foundation-chronos3.md` | Why online LoRA adaptation of Chronos-3 was unstable after a drift: reproduction on CPU and two GPUs, cause, the fix (the drift boost raises the head's rate only) and the variants that were rejected. |
| `2026-12-10-foundation-forecasting.md` | Online forecasting: a frozen forecaster against the same one adapted online with LoRA (rolling origin, ETTh1 and a synthetic series), covariates and several variables with Chronos-2 and Chronos-3, masks against forward filling for missing values. |
| `2026-12-10-foundation-automl.md` | FoundationAutoML against each of its candidates run alone, with and without budgets, on drifting streams and two UCR datasets. |
| `2026-12-10-foundation-research.md` | Four research questions with their experiments: adaptive-rank LoRA, what to do with the head at a drift, Learning without Forgetting with a frozen teacher, a drift signal from calibration. Positive and negative results. |
| `2026-12-11-multilabel.md` | Multi-label learning: binary relevance and classifier chains on five public datasets, a cross-check of the chain against river, and foundation learners on PTB-XL (ECGs, five diagnostic groups). |
| `2026-12-11-foundation-text.md` | Text encoders (all-MiniLM-L6-v2 and three more), long texts read in pieces and comments with several labels (GoEmotions) with the foundation learners; first, 20 Newsgroups as a stream, stationary and with renamed labels, against hashed word counts. |
| `2026-12-11-foundation-variates.md` | Several variables per window in the classification learners: one, three and twelve ECG leads of PTB-XL and two UEA datasets, each variable encoded on its own or jointly; variables of different lengths; adapters in the mixing layers. |
| `2026-12-11-rust-core.md` | Python loops moved into the Rust core (multi-label learners and metrics, file reader, evaluation in blocks): every prediction compared before and after, and the time saved. |
| `2026-12-11-foundation-shrink-head.md` | Keeping, resetting or shrinking the classification head at a drift: four model families on three UCR datasets with renamed labels. |
| `2026-12-11-foundation-missing-embeddings.md` | Embeddings of series with gaps: the model's own mask against forward filling, on two UCR datasets and four model families. |
| `2026-12-09-foundation-forgetting.md` | Foundation models: prioritised replay, distillation and Elastic Weight Consolidation against forgetting; one set of adapter weights per concept on a recurring stream; a label-free drift signal from the embeddings. Synthetic streams and UCR datasets. |
| `2026-12-21-foundation-statistics.md` | `statistics=k` in the foundation learners: the mean, deviation, minimum and maximum of pieces of each variable, which the models' scaling removes, next to the embedding of a frozen model (the recipe of arXiv 2510.26777) and into the head of an adapted one; PAMAP2, against the statistics without a model |
| `2026-12-21-foundation-timestral.md` | Timestral (Mistral AI; 5, 28 and 209 M parameters) through the benchmarks of the Chronos models: forecasting on hourly series and on irregular sensor readings, classification on PAMAP2 and two UEA datasets |
| `2026-12-22-pipelines.md` | Incremental transforms, features per entity, pipelines and chunked reading: what was checked (once per event, original representation with late labels, no use of future labels) and what they cost (under a microsecond per transform, a 2-million-row CSV in 41 MB instead of 1,651 MB) |
| `2026-12-22-session.md` | Recoverable sessions: an interrupted run finished in another process against the uninterrupted one, repetitions and early labels, a Kafka worker through a crash and a rebalance against a real broker; cost of a checkpoint (19 ms and 0.9 MB with 5,000 waiting observations) and throughput of the worker (26,400 messages per second) |
| `2026-12-22-anomaly-speed.md` | Half-Space Trees, LODA, RS-Hash and Random Cut Forest made faster with scores bit for bit the same: 1.8 to 3.2 times less time per block for the first three (now ahead of PySAD's compiled engine), 1.3 to 1.4 for the forest; what changed and how equality was checked |
| `2026-12-22-deep-learning.md` | `fugaxml.deep`: a PyTorch module as an online learner, resumed in the middle of a micro-batch with equal predictions; binary cross-entropy and focal loss on a per-machine LSTM with rare labels (macro-F1 53.6 and 66.3 over five seeds) |
| `2026-12-22-probabilistic-metrics.md` | Metrics of probabilities against scikit-learn and their cost; AUC of probabilities against AUC of classes, cumulative and windowed, through a change; adaptive prediction intervals by label delay before and after a change (90 % held where a fixed quantile fell to 82 to 86 %), with CapyMOA's intervals for reference; multi-label selection by Hamming loss, macro-F1 or cost, and labels learned as each is confirmed |
| `2026-12-22-final-experiment.md` | Final experiment: 20 simulated machines, rare failures, a drift at a known time, late, missing and repeated labels and a restart, with an adaptive random forest and a Hoeffding tree: macro-F1, PR-AUC, false alarms per machine and day, notice before a failure, recovery after the drift, throughput, p99, memory of model, waiting observations and history, and the time to save and restore. |
| `2026-12-23-stability.md` | Six checks before 0.7.1: infinite values (computed with by all 38 classifiers and regressors, now refused; cost 0.4 to 2.8 % on the fastest calls), the threshold of Half-Space Trees, errors of the monitoring callback, models of 0.6.0 read by this version (50 of 50 the same), damaged checkpoints, clean installation with Python 3.9 to 3.14 and NumPy 1.22 to 2.5, and memory over 2,000,000 instances. |
| `2026-12-23-anomaly-alerts.md` | `fugaxml.alerts`: calibrators, thresholds, alert rules and anomaly pipelines. Outputs checked against an independent implementation; a conformal calibrator holds four detectors at or under 1 % of alerts on normal data of three real datasets; alert rules against 120 synthetic incidents (a threshold alone 95 % found with 670 to 1,600 false alarms, three in a row 66 % with 23, the anomaly likelihood 92 % with 36); SPOT alarms 1.7 to 33 times its risk on clean data, a property of the algorithm; `DriftAdaptiveDetector` did not help; cost per stage |
| `2026-12-27-deep-learning-0.9.md` | What 0.9.0 adds to `fugaxml.deep`: partial labels with masked losses (macro-F1 60.9 with half of the labels hidden, 30.3 if they are written as 0); the adaptive focal loss with learned thresholds (56.7 to 62.6, still behind the focal loss at 0.5, 66.3); prediction in blocks, GPU and mixed precision on an RTX 4060 and an RTX 2070; target normalisation; forgetting and plasticity with and without replay. |
| `2026-12-27-data-integration.md` | Streams over pandas, Polars, Arrow and Parquet (the same instances through each; cost per instance and peak memory), the new transforms (cost per update; `SelectKBest` takes kNN from 86.5 % to 93.8 % and does nothing for naive Bayes; feature hashing loses 14 points against one-hot), and the adapters for River, scikit-learn, PySAD and PyOD models (same predictions as in their own loops, and their cost next to FugaxML's own learners). |
| `2026-12-27-webassembly.md` | `fugaxml-wasm`: the core compiled to WebAssembly with JavaScript bindings, TypeScript definitions, a worker and the playground. 32 of 33 results identical to the Python API to the last bit (the other in its last digit); one generator (`RandomRBF`) differs from native in 4.3 % of its values by up to 4e-14; 59 % to 99 % of native speed in Node.js; 837 KiB of module (273 KiB with gzip). Scripts and results in `wasm/`. |
| `2026-12-28-production-reliability.md` | Checkpoints that survive a crash while saving, damage and old owners (71 kinds of damage, a writer killed 40 times, 0.8.0 checkpoints read); the Kafka worker against three brokers, frozen workers and containers as hosts; a run of 20.4 hours (not the 24 planned) with 432 injected failures: 44.2 million readings, every label learned once, no reading published with two values, no memory growth; what a checkpoint costs (5 to 6 ms more than 0.8.0); Grafana dashboard and Kubernetes manifests (validated, not run on a cluster). Scripts and results in `reliability/`. |
| `foundation/` | Benchmark scripts and results (`results.json`, `results_adapt.json`) of these reports; `bench_models.py` and `results_models.json` measure every supported model (table in `docs/foundation.md`); `bench_external.py` and `results_external.json` run TimesFM, MOMENT and PatchTST through `from_torch` (table in `docs/foundation-custom-models.md`). |
| `multilabel/` | Scripts and results of the multi-label report: `bench_multilabel.py` (MEKA datasets, and river with the `river` argument) and `bench_ptbxl.py` (PTB-XL from PhysioNet). |
| `automl-metrics/` | AutoML selection metrics (kappa, F1...): what CapyMOA does, measured effect and raw data. |
| `scripts/` | Measurement scripts used in those investigations (run from the repository root with `.venv/bin/python`, with `JAVA_HOME=.tools/jdk` for CapyMOA). |

Notes:

* The project was called `rustystream` until 2026-11-30, when it was
  renamed FugaxML (`fugaxml`). Reports and scripts use the new name; the raw
  data files (`.csv`, `.jsonl`, `.json`, `.log`) were produced before the
  rename and keep the old one.

* The reports of the four agents (Nov 28) were written **before** the MOA
  compatibility modes were removed (Nov 29): the figures with
  `moa_compat=True` or `capymoa_compat=True` describe modes that no longer
  exist. The current comparisons of the default behaviour ("equal or better")
  are in the tests in `python/tests/` and summarised in `docs/DECISIONS.md`.
* Unless stated otherwise, the figures in the reports were measured by the
  agents; the integration checked that all tests pass, it did not repeat
  every measurement.
| `stability/memory_all.json`, `stability/memory_csmote_200k.json` | Resident memory of every classifier, regressor and anomaly detector over 2,000,000 instances (2026-12-30); read with `docs/memory.md`. 33 of 46 change by less than 2 MB over the last million; the regression forests of 100 trees take about 2.5 GB; `CSMOTE` grows without a limit. |
| `2026-12-30-benchmarks.md` | The formal comparison with CapyMOA 0.15.1 and River 0.27.0 run again for 1.0.0, on three synthetic and three real datasets (Electricity, Covertype, Airlines): 2.0 to 25.0 times less time than CapyMOA end to end and 5.1 to 619.3 than River, accuracy level with CapyMOA; one CapyMOA run killed for memory; the PySAD comparison not repeated. |
