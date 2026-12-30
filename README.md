<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/joseEnrique/fugaxml/main/docs/assets/logo-dark.svg">
    <img alt="FugaxML" src="https://raw.githubusercontent.com/joseEnrique/fugaxml/main/docs/assets/logo.svg" width="420">
  </picture>
</h1>

<p align="center">
  <b>Fast online machine learning for data streams.</b><br>
  A Rust core with a Python API: every instance is seen once and gone.
</p>

<p align="center">
  <a href="https://github.com/joseEnrique/fugaxml/blob/main/LICENSE"><img alt="License: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue"></a>
  <a href="https://pypi.org/project/fugaxml/"><img alt="PyPI" src="https://img.shields.io/pypi/v/fugaxml"></a>
  <a href="https://crates.io/crates/fugaxml"><img alt="crates.io" src="https://img.shields.io/crates/v/fugaxml"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-blue">
  <img alt="Rust 1.80+" src="https://img.shields.io/badge/rust-1.80%2B-orange">
</p>

*Fugax* is Latin for "fleeting": in stream learning each instance passes
once, the model learns from it, and it is gone.

## Installation

```bash
pip install fugaxml
```

Python 3.9 or newer, on Linux, macOS and Windows. No Java and no compiler
needed. Optional: `pip install pandas matplotlib` for per-window tables and
plots. From Rust: `cargo add fugaxml`.

## Quick start

### 1. Your first model

A data stream arrives one instance at a time. For each one the model first
predicts, then learns from it:

```python
from fugaxml.stream.generator import SEA
from fugaxml.classifier import HoeffdingTree

stream = SEA()                                  # synthetic stream, no files needed
model = HoeffdingTree(stream.get_schema())

correct = 0
for _ in range(10_000):
    instance = stream.next_instance()
    if model.predict(instance) == instance.y_index:   # test first...
        correct += 1
    model.train(instance)                             # ...then learn
print(f"accuracy: {correct / 10_000:.1%}")            # about 86 %
```

### 2. Evaluate a model in one call

`prequential_evaluation` runs the same test-then-train loop for you (in Rust,
so it is much faster) and collects the metrics:

```python
from fugaxml.classifier import AdaptiveRandomForestClassifier
from fugaxml.evaluation import prequential_evaluation

stream = SEA()
forest = AdaptiveRandomForestClassifier(stream.get_schema(), ensemble_size=30)
results = prequential_evaluation(stream, forest, max_instances=20_000, window_size=5_000)

print(results.cumulative.accuracy())   # in percent, e.g. 88.7
print(results.cumulative.kappa())
print(results.wallclock())             # seconds
```

### 3. Use your own data

```python
from fugaxml.stream import stream_from_file, NumpyStream
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation

stream = stream_from_file("my_data.csv")      # or .arff; the last column is the class
# or from NumPy arrays:
# stream = NumpyStream(X, y)

model = HoeffdingTree(stream.get_schema())
results = prequential_evaluation(stream, model)
```

### 4. Detect a change in the data (concept drift)

```python
import numpy as np
from fugaxml.drift.detectors import ADWIN

detector = ADWIN()
data = np.concatenate([np.random.normal(0, 1, 1000), np.random.normal(3, 1, 1000)])
for i, x in enumerate(data):
    detector.add_element(x)
    if detector.detected_change():
        print(f"change detected at {i}")      # shortly after 1000
```

Longer examples with their output, one per task (classification, regression,
several labels per instance, drift, anomalies, clustering, reading data,
evaluation, saving, model selection, whole arrays, sensors at different
rates, readings at irregular times), are in
[docs/examples](https://github.com/joseEnrique/fugaxml/tree/main/docs/examples)
and on the [website](https://fugaxml.github.io/).

Every algorithm follows the same pattern: classifiers in `fugaxml.classifier`,
regressors in `fugaxml.regressor`, anomaly detectors in `fugaxml.anomaly`,
and so on (full list below).

## What's included

The Python API is compatible with CapyMOA's: same classes, parameters and
evaluation functions.

| Task | Algorithms | Import from |
|---|---|---|
| **Classification**: trees | `HoeffdingTree`, `EFDT`, `HoeffdingAdaptiveTree`, `StochasticGradientTree` | `fugaxml.classifier` |
| **Classification**: ensembles | `AdaptiveRandomForestClassifier`, `StreamingRandomPatches`, `OnlineBagging`, `LeveragingBagging`, `OnlineAdwinBagging`, `OzaBoost`, `OnlineSmoothBoost`, `StreamingGradientBoostedTrees`, `DynamicWeightedMajority` | `fugaxml.classifier` |
| **Classification**: other | `NaiveBayes`, `KNN`, `WeightedkNN`, `SAMkNN`, `SGDClassifier`, `PassiveAggressiveClassifier`, `CSMOTE`, `MajorityClass`, `NoChange` | `fugaxml.classifier` |
| **Regression**: trees and ensembles | `FIMTDD`, `ORTO`, `ARFFIMTDD`, `AdaptiveRandomForestRegressor`, `SOKNL`, `SOKNLBT`, `ShrubsRegressor`, `StochasticGradientTree`, `StreamingGradientBoostedRegression` | `fugaxml.regressor` |
| **Regression**: other | `KNNRegressor`, `SGDRegressor`, `PassiveAggressiveRegressor`, `TargetMean`, `FadingTargetMean`, `NoChange` | `fugaxml.regressor` |
| **Concept drift** (on a model's errors) | `ADWIN`, `DDM`, `EDDM`, `RDDM`, `HDDMAverage`, `HDDMWeighted`, `PageHinkley`, `CUSUM`, `GeometricMovingAverage`, `EWMAChart`, `STEPD`, `SEED`, `OPTWIN`, `STUDD` | `fugaxml.drift.detectors` |
| **Data drift** (on the inputs) | `KolmogorovSmirnov`, `AndersonDarling`, `CramerVonMises`, `ChiSquare`, `PSI`, `Hellinger`, `JensenShannon`, `KLDivergence`, `Wasserstein`, `EnergyDistance`, `MMD`, `D3`, `BNDM` | `fugaxml.drift.detectors` |
| **Anomaly detection** | `HalfSpaceTrees`, `RobustRandomCutForest`, `StreamingIsolationForest`, `OnlineIsolationForest`, `IForestASD`, `AdaptiveIsolationForest`, `Loda`, `RSHash`, `StreamRHF` | `fugaxml.anomaly` |
| **Alerts from anomaly scores** | `ConformalScoreCalibrator`, `RollingQuantileCalibrator`, `GaussianTailCalibrator`, `AnomalyLikelihood`, `SPOTProbabilityCalibrator`, `StaticThreshold`, `QuantileThreshold`, `AdaptiveThreshold`, `DynamicThreshold`, `Hysteresis`, `ConsecutiveAnomalies`, `AlertCooldown`, `AnomalyPipeline` (the `\|` operator), `AnomalyEnsemble`, `DriftAdaptiveDetector`, `incident_metrics` | `fugaxml.alerts` |
| **Clustering** | `Clustream`, `Clustream_with_kmeans`, `Denstream_with_dbscan`, `ClusTree` | `fugaxml.cluster` |
| **AutoML** | `AutoClass`, `SuccessiveHalvingClassifier`, `BanditClassifier` | `fugaxml.automl` |
| **AutoML**: additional methods | `AdaptiveModelSelectionClassifier`, `SuccessiveHalvingRegressor`, `BanditRegressor`, `AdaptiveModelSelectionRegressor` | `fugaxml.automl` |
| **Synthetic streams** | `SEA`, `AgrawalGenerator`, `RandomRBFGenerator`, `RandomRBFGeneratorDrift`, `RandomTreeGenerator`, `HyperPlaneClassification`, `HyperPlaneRegression`, `LEDGenerator`, `LEDGeneratorDrift`, `WaveformGenerator`, `WaveformGeneratorDrift`, `STAGGERGenerator`, `SineGenerator`, `MixedGenerator` | `fugaxml.stream.generator` |
| **Drifting streams** | `DriftStream`, `AbruptDrift`, `GradualDrift`, `RecurrentConceptDriftStream` | `fugaxml.stream.drift` |
| **Data and evaluation** | `stream_from_file` (ARFF, CSV), `NumpyStream`, `prequential_evaluation`, `prequential_evaluation_multiple_learners`, `prequential_evaluation_anomaly`, classification / regression / anomaly / clustering evaluators | `fugaxml.stream`, `fugaxml.evaluation` |

Every model can be saved and loaded (`save` / `load`, or pickle).

### Three ways to use it

| API | For | Example |
|---|---|---|
| Python, high level | schemas, streams, learners and evaluators | `fugaxml.classifier.HoeffdingTree(schema)` |
| Python, NumPy arrays | maximum speed: whole arrays processed in Rust in one call | `fugaxml.HoeffdingTree(n_features, n_classes).prequential(X, y)` |
| Rust | Rust applications, no Python | `fugaxml::HoeffdingTree::new(...)` |

A part of the library also runs in browsers and Node.js, compiled to
WebAssembly: see [JavaScript and TypeScript](https://github.com/joseEnrique/fugaxml/blob/main/docs/javascript.md)
and the [playground](https://fugaxml.github.io/playground/), where models
learn side by side in the page.

The algorithms follow MOA's reference implementations. Speed, memory and
accuracy are measured with the benchmarks in this repository (see
[Results](#results)).

* Technical decisions and differences from MOA: [`docs/DECISIONS.md`](https://github.com/joseEnrique/fugaxml/blob/main/docs/DECISIONS.md)
* Benchmark methodology: [`benchmarks/README.md`](https://github.com/joseEnrique/fugaxml/blob/main/benchmarks/README.md)
* Raw results: [`benchmarks/results/`](https://github.com/joseEnrique/fugaxml/tree/main/benchmarks/results/)

## More Python usage

Streams, learners and evaluators, instance by instance or in one call:

```python
from fugaxml.stream import stream_from_file
from fugaxml.classifier import HoeffdingTree, AdaptiveRandomForestClassifier
from fugaxml.evaluation import prequential_evaluation
from fugaxml.evaluation.visualization import plot_windowed_results

stream = stream_from_file("benchmarks/data/rbf20.arff")     # .arff or .csv
schema = stream.get_schema()

ht = HoeffdingTree(schema, grace_period=200, confidence=1e-3)
arf = AdaptiveRandomForestClassifier(schema, ensemble_size=100, number_of_jobs=4)

r_ht = prequential_evaluation(stream, ht, window_size=10_000)
r_arf = prequential_evaluation(stream, arf, window_size=10_000)

print(r_arf.cumulative.accuracy(), r_arf.cumulative.kappa(), r_arf.wallclock())
print(r_arf.windowed.metrics_per_window()[["instances", "accuracy", "kappa_t"]])
plot_windowed_results(r_ht, r_arf, metric="accuracy", figure_name="accuracy")

# Instance by instance
stream.restart()
learner = HoeffdingTree(schema)
for instance in stream:
    prediction = learner.predict(instance)      # None until there is a vote
    learner.train(instance)
```

What is available: `Schema` (incl. `from_custom`), `Stream`, `NumpyStream`,
`ARFFStream`, `CSVStream`, `stream_from_file`; `Instance`/`LabeledInstance`;
`ClassificationEvaluator`, `ClassificationWindowedEvaluator`,
`PrequentialResults`, `prequential_evaluation`,
`prequential_evaluation_multiple_learners`, `write_to_file`;
`plot_windowed_results`; `ADWIN`. The metrics (accuracy, kappa, temporal
kappa, kappa M, micro, macro and per-class F1/precision/recall) use MOA's
definitions, names and order, as percentages.

With `optimise=True` (the default), a fugaxml classifier and an in-memory
stream, `prequential_evaluation` runs the whole loop in Rust. With
any other object that has `predict`/`train`, and with a subclass that
redefines one of them, it uses an equivalent Python loop.

Streams are loaded entirely into memory; MOA command-line configuration
strings and `minibatch_size` are not supported.

## Foundation models

A pretrained time-series model (Chronos-T5, Chronos-Bolt, Chronos-2 or
Chronos-3) can turn each window of a series into an embedding for any online
model, and forecast. It runs on PyTorch
when `pip install "fugaxml[foundation]"` is used, and otherwise (Chronos-T5
only) on a built-in Rust backend that needs nothing else.

```python
from fugaxml.foundation import FoundationModel, OnlineTransferLearner
from fugaxml.classifier import AdaptiveRandomForestClassifier

encoder = FoundationModel.from_pretrained("amazon/chronos-t5-tiny")
learner = OnlineTransferLearner(stream.get_schema(), encoder, AdaptiveRandomForestClassifier)
results = prequential_evaluation(stream, learner)

paths = encoder.forecast(past_values, prediction_length=12)   # (20, 12) sample paths
```

The encoder is frozen: only the model on top learns. With PyTorch,
`OnlineAdapterLearner` also adapts the encoder online (LoRA, microbatches,
replay, with optional distillation) and `DriftAwareFoundationLearner` lets a drift
detector decide when, and can return to the weights of a concept that comes back. See
[docs/foundation.md](https://github.com/joseEnrique/fugaxml/blob/main/docs/foundation.md)
for what is supported, the limits and the measurements.

Models from other libraries (TimesFM, MOMENT, PatchTST, text encoders, a
network of your own) plug in with `FoundationModel.from_torch` or a ready
loader; the step-by-step guide is
[docs/foundation-custom-models.md](https://github.com/joseEnrique/fugaxml/blob/main/docs/foundation-custom-models.md).

Tabular foundation models (TabICL, TabPFN) learn in context: `OnlineInContextLearner`
keeps a bounded set of labelled instances as their context. The step-by-step guide is
[docs/foundation-tabular.md](https://github.com/joseEnrique/fugaxml/blob/main/docs/foundation-tabular.md).

More guides, each with a complete example that was run as written:

| To | Read |
|---|---|
| Stop a learner, a forecaster or a model selection and continue later exactly where it was | [Saving and resuming](https://github.com/joseEnrique/fugaxml/blob/main/docs/foundation-checkpoints.md) |
| Forecast a series as it arrives, with covariates, several variables, missing values or irregular timestamps | [Forecasting](https://github.com/joseEnrique/fugaxml/blob/main/docs/foundation-forecasting.md) |
| Let the stream choose among model configurations, within a budget | [AutoML for foundation models](https://github.com/joseEnrique/fugaxml/blob/main/docs/foundation-automl.md) |
| Impute, scale and encode as the data arrives, add features from the past of each machine, read a CSV file in chunks or any source once | [Pipelines and data read as it arrives](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/pipelines.md) |
| Score probabilities (ROC AUC, PR-AUC, Brier, calibration), learn each failure type when it is confirmed, choose multi-label models by macro-F1 or cost, put intervals around a regressor | [Probabilities, failure types with their own delay, and intervals](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/probabilities-and-intervals.md) |
| Watch a running model: latencies, label coverage and delay, expirations, drift, model changes, checkpoints; optional Prometheus exporter | [Watching a model in production](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/monitoring.md) |
| Read a pandas or Polars frame, an Arrow table or reader, a Parquet file larger than memory, or an asynchronous source | [Streams from pandas, Polars, Arrow and Parquet](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/data-sources.md) |
| Scale without being moved by extreme values, add rolling variances and quantiles, hash categories into a fixed width, select features as the stream goes | [Scaling, rolling statistics, hashing and feature selection](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/feature-engineering.md) |
| Run the River, scikit-learn, PySAD or PyOD model you already have inside FugaxML, and move to FugaxML's own in steps | [Bring your River, scikit-learn, PySAD and PyOD models](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/adapters.md) |
| Turn the scores of any anomaly detector into alerts: calibrate them, set a threshold, require several in a row, count detected incidents and false alarms | [From anomaly scores to alerts](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/anomaly-alerts.md) |
| See what every learner supports: missing values, new categories, weights, blocks, late labels, persistence, optional dependencies | [What each learner supports](https://github.com/joseEnrique/fugaxml/blob/main/docs/capabilities.md) |
| Train a PyTorch network of your own (an LSTM, for example) online, in micro-batches with replay and checkpoints; partial labels, rare labels, a GPU, and how much it forgets | [A PyTorch network that learns from a stream](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/deep-learning.md) |
| Consume readings and labels from two Kafka topics and publish predictions, with recovery after a crash, a rebalance, a broker failure or a damaged checkpoint, on several machines; Kubernetes manifests and a Grafana dashboard | [Readings and labels from Kafka](https://github.com/joseEnrique/fugaxml/blob/main/docs/streaming-kafka.md) |
| Save state that survives a crash while saving, check a checkpoint, fall back to the previous one, and keep an old worker from overwriting a new one | [Checkpoints that survive failures](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/checkpoints.md) |
| Evaluate in blocks, or with labels that arrive late, out of order or never | [Evaluation protocols](https://github.com/joseEnrique/fugaxml/blob/main/docs/evaluation-protocols.md) |
| Come from River or CapyMOA: the same program in both, and which name is which | [Moving from River](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/migrating-from-river.md), [Moving from CapyMOA](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/migrating-from-capymoa.md) |
| Choose a synthetic stream, put a change of concept where you want it, or find the real datasets the reports use | [Datasets: synthetic and real](https://github.com/joseEnrique/fugaxml/blob/main/docs/examples/datasets.md) |
| Look up a class, a function or a parameter | [Python API reference](https://github.com/joseEnrique/fugaxml/blob/main/docs/api/README.md); the Rust crate on [docs.rs](https://docs.rs/fugaxml) |
| Know what a 1.x release may change, how something is retired and which saved models are read | [Stability and deprecation policy](https://github.com/joseEnrique/fugaxml/blob/main/docs/stability.md) |
| Repeat an experiment and get the same numbers, on one thread or several | [Reproducibility](https://github.com/joseEnrique/fugaxml/blob/main/docs/reproducibility.md) |
| Know how much memory a learner can take and which parameter bounds it | [Memory guarantees](https://github.com/joseEnrique/fugaxml/blob/main/docs/memory.md) |
| Predict several labels per instance (binary relevance, classifier chains and ensembles, foundation models) | [Multi-label classification](https://github.com/joseEnrique/fugaxml/blob/main/docs/multi-label.md) |

## Usage with NumPy arrays

```python
import numpy as np
import fugaxml as fx

X, y, info = fx.read_arff("benchmarks/data/rbf20.arff")   # C-contiguous float64, uint32
# fx.read_csv("data.csv", class_index=-1, nominal=None, delimiter=",")
model = fx.AdaptiveRandomForest(info["n_features"], info["n_classes"], info["categorical"],
                                n_models=100, n_jobs=4, seed=1)

# Full prequential loop inside Rust: predict -> metrics -> train, per sample.
r = model.prequential(X, y, window_size=10_000)
print(r["accuracy"], r["macro_f1"], r["log_loss"], r["instances_per_second"])

model.learn_one(X[0], int(y[0])); model.predict_one(X[0]); model.predict_proba_one(X[0])
model.predict(X[:1000]); model.predict_proba(X[:1000])

# Stream in chunks with a persistent evaluator (same result as a single call)
ev = fx.PrequentialEvaluator(n_classes=info["n_classes"], window_size=10_000)
tree = fx.HoeffdingTree(info["n_features"], info["n_classes"])
for i in range(0, len(y), 4096):
    ev.process(tree, X[i:i + 4096], y[i:i + 4096])

# Save and load (also pickle and copy.deepcopy)
tree.save("tree.fxm")
tree2 = fx.load("tree.fxm")
```

Inputs: `X` must be a `float64`, 2‑D, C‑contiguous `numpy.ndarray`; `y`, a
1‑D integer array of class indices. Categorical features: integer index
as `float`, with `categorical=[0, 4, 0, ...]` (0 = numeric, n =
cardinality). `NaN` = missing value. Any violation raises
`TypeError`/`ValueError` with the reason; there are no silent copies.

## Usage from Rust

```rust
use std::sync::Arc;
use fugaxml::{data, Classifier, HoeffdingTree, HoeffdingTreeConfig, Persist, PrequentialEvaluator};

let d = data::read_arff("benchmarks/data/sea.arff")?;
let mut tree = HoeffdingTree::new(Arc::new(d.schema.clone()), HoeffdingTreeConfig::default())?;
let mut eval = PrequentialEvaluator::new(d.schema.n_classes(), 10_000);
eval.process(&mut tree, &d.x, &d.y, None)?;
println!("{:.4} {:.0} inst/s", eval.cumulative().accuracy(), eval.instances_per_second());

let mut proba = vec![0.0; d.schema.n_classes()];
tree.predict_proba_into(d.row(0), &mut proba);     // no memory allocations
tree.learn(d.row(0), d.y[0] as usize, 1.0);

tree.save("tree.fxm")?;
let restored = HoeffdingTree::load("tree.fxm")?;
```

## Building from source

```bash
# From the repository (requires Rust >= 1.80, a C linker and Python >= 3.9)
python -m venv .venv && . .venv/bin/activate
pip install maturin
maturin develop --release                # builds and installs `fugaxml` into the environment
pip install pandas matplotlib            # optional: per-window tables and plots

# Wheels and sdist
maturin build --release --out dist       # abi3 wheel (Python >= 3.9) for this platform
maturin sdist --out dist
pip install dist/fugaxml-*.whl
```

Releases: pushing a version tag (`v*`) runs `.github/workflows/wheels.yml`,
which builds the wheels for Linux (x86‑64 and aarch64, manylinux and
musllinux), macOS (x86‑64 and arm64) and Windows plus the sdist, and publishes
them to PyPI and the `fugaxml` crate to crates.io.

## Commands

```bash
# --- Rust ---------------------------------------------------------------
cargo build --release -p fugaxml                 # library + CLI (target/release/fugaxml)
cargo test  --release -p fugaxml                 # core tests
cargo run   --release -p fugaxml --example quickstart
cargo bench -p fugaxml                           # Criterion microbenchmarks
cargo bench -p fugaxml -- hoeffding_tree         # a single group

# --- CLI: data and reproducible experiments -------------------------------
target/release/fugaxml gen rbf --n 200000 --features 20 --classes 5 --centroids 50 \
    --concept-len 50000 --seed 1 --out benchmarks/data/rbf20.arff
target/release/fugaxml run --data benchmarks/data/rbf20.arff --model arf --trees 100 --jobs 4
target/release/fugaxml run --data benchmarks/data/rbf20.arff --model ht --mode latency
target/release/fugaxml help

# --- Python ---------------------------------------------------------------
maturin develop --release
pip install pytest pandas matplotlib
pytest python/tests                                  # array API, high-level API, Rust <-> Python
python python/examples/quickstart.py
python python/examples/capymoa_style.py

# --- Comparison with CapyMOA and River -------------------------------------
pip install psutil capymoa river                     # capymoa requires torch (CPU) and a JDK on PATH
python benchmarks/compare.py                         # full suite
python benchmarks/compare.py --quick                 # short version
```

## Results

<img alt="Wall time of the same models in River, CapyMOA and FugaxML" src="https://raw.githubusercontent.com/joseEnrique/fugaxml/main/docs/assets/times-river-capymoa.png" width="820">

Measured on 2026‑11‑27 on a 16-vCPU (QEMU), 7.7 GiB virtual machine,
with fugaxml 0.1.0, CapyMOA 0.15.1 (OpenJDK 21) and River 0.27.0, all three
on the same ARFF files and with the same configuration. Full table,
accuracy windows and raw data in
[`benchmarks/results/2026-11-27-cpu/`](https://github.com/joseEnrique/fugaxml/blob/main/benchmarks/results/2026-11-27-cpu/summary.md).

The comparison was repeated on 2026-12-22 on the same machine with fugaxml
0.6.0 and the same versions of the other two, with two protocols more
(blocks of 256 rows learned right after they are predicted, and learned
1,024 rows later, in separate tables), three repetitions of River and the
spread of every run:
[`benchmarks/results/2026-12-22/`](https://github.com/joseEnrique/fugaxml/blob/main/benchmarks/results/2026-12-22/summary.md).
It was run again on 2026-12-30 for 1.0.0, with the real datasets
(Electricity, Covertype, Airlines) as well:
[`docs/reports/2026-12-30-benchmarks.md`](https://github.com/joseEnrique/fugaxml/blob/main/docs/reports/2026-12-30-benchmarks.md).
The figures and the chart below are those of 2026-11-27.

Prequential evaluation, medians. CapyMOA's time includes parsing the
ARFF (MOA reads it inside the loop), so the fair comparison is the
**end-to-end** one: fugaxml's reading + evaluation against CapyMOA's
time.

| Dataset (rows) | Model | Threads | Time fugaxml (end to end) | Time CapyMOA | Time River | fugaxml is N times faster than CapyMOA | fugaxml is N times faster than River | Accuracy fugaxml / CapyMOA / River |
|---|---|---:|---:|---:|---:|---:|---:|---|
| rbf20 (200k) | Naive Bayes | 1 | 0.52 s | 2.17 s | 21.8 s | 4.2 | 41.8 | 0.4375 / 0.4375 / 0.4375 |
| rbf20 (200k) | Hoeffding Tree | 1 | 0.55 s | 2.83 s | 15.5 s | 5.1 | 28.0 | 0.8607 / 0.8603 / 0.8508 |
| rbf20 (100k) | OzaBag (10 models) | 1 | 1.12 s | 5.79 s | 75.6 s | 5.2 | 67.5 | 0.9183 / 0.9186 / 0.9213 |
| rbf20 (100k) | ARF (100 trees) | 1 | 25.7 s | 114.3 s | 122.9 s | 4.4 | 4.8 | 0.9934 / 0.9878 / 0.9521 |
| rbf20 (100k) | ARF (100 trees) | 4 | 7.41 s | 65.9 s | – | 8.9 | – | 0.9934 / 0.9878 / – |
| sea (200k) | Naive Bayes | 1 | 0.10 s | 0.91 s | 14.8 s | 8.9 | 145 | 0.8368 / 0.8368 / 0.8368 |
| sea (200k) | Hoeffding Tree | 1 | 0.11 s | 1.02 s | 4.27 s | 9.1 | 38.1 | 0.8473 / 0.8472 / 0.8462 |
| sea (100k) | OzaBag (10 models) | 1 | 0.23 s | 0.82 s | 20.1 s | 3.6 | 87.6 | 0.8754 / 0.8751 / 0.8739 |
| sea (100k) | ARF (100 trees) | 1 | 6.94 s | 46.1 s | 56.9 s | 6.6 | 8.2 | 0.8929 / 0.8922 / 0.8919 |
| sea (100k) | ARF (100 trees) | 4 | 2.01 s | 29.6 s | – | 14.7 | – | 0.8929 / 0.8922 / – |
| mixed (200k) | Naive Bayes | 1 | 0.15 s | 0.40 s | 16.6 s | 2.6 | 110 | 0.7831 / 0.7831 / 0.7951 |
| mixed (200k) | Hoeffding Tree | 1 | 0.20 s | 0.49 s | 8.01 s | 2.5 | 40.8 | 0.9190 / 0.9062 / 0.9090 |

"N times faster" = the other library's time divided by fugaxml's: 4.2
means fugaxml takes 4.2 times less time. The River columns also use
end-to-end times (they include converting each row to a `dict`).

* **Speed**: 2.5 to 9.1 times faster than CapyMOA with one thread and
  8.9 to 14.7 with four threads on ARF. Counting only the evaluation loop
  (without data reading), the advantage on NB and HT rises to 8.7–46 times faster; on ARF it barely
  changes. The tightest case is single-threaded ARF (4.6 times faster), dominated by the
  evaluation of split candidates, which uses the same formulas as MOA.
* **Quality**: equal to or better than CapyMOA and River in every row except
  two, explained below.
  * Against CapyMOA: NB matches to four decimals; HT is equal or
    better (up to +0.013 on `mixed`); ARF is better (0.9934 versus 0.9878 on
    `rbf20`) because MOA gives every tree the same sequence of feature
    subspaces (`docs/DECISIONS.md`, item 3).
  * Missing values: for training, MOA discards the instances that lack the
    attribute of a split node, and predicts them with that node's counts.
    fugaxml averages the branches when predicting and uses them for training
    (`missing_split`, item 7). On `mixed` (5 % missing) the Hoeffding
    Tree goes from 0.9062 (MOA) to 0.9190, above River (0.9090).
  * OzaBag on `rbf20` (0.9183 versus 0.9186 for CapyMOA and 0.9213 for River):
    this is seed noise. With 40 seeds fugaxml gives 0.9204 ± 0.0036 and
    River, with 13, 0.9203 ± 0.0032 (`ozabag_seeds.json`).
  * NB on `mixed` against River (0.7831 versus 0.7951): River's `GaussianNB`
    treats nominal features as numeric. Declaring them
    numeric, fugaxml gives exactly 0.7951, with worse log loss (0.610
    versus 0.568); it is a schema choice, not a different model
    (item 8).
  * With `nb_zero_fallback=False` and `missing_split="stop"`, in the test with
    10 % missing values the Hoeffding Tree gives the same predictions as
    CapyMOA on 100 % of the instances.
* **Per-sample latency** (predict + train from Python, `rbf20`):
  Hoeffding Tree p50 1.2 µs / p99 1.3 µs (CapyMOA 12.7 / 23.3 µs; River
  67.5 / 77.7 µs); ARF (100 trees) p50 347 µs / p99 504 µs (CapyMOA 1,496 / 3,855 µs;
  River 1,182 / 1,515 µs).
* **Startup**: importing fugaxml is instantaneous; CapyMOA takes 1.30 s
  (JVM startup) and River 0.47 s.

### CPU and memory used

CPU = user + system seconds of all threads of the process, from the start
of data reading until the end of the evaluation (median). For
CapyMOA it includes the JVM's JIT and garbage-collection threads, which
live in the same process. "Busy cores" = CPU / wall-clock time. Max RSS
= peak resident memory of the whole process (interpreter, data,
runtime and model).

| Dataset | Model | Threads | CPU fugaxml | CPU CapyMOA | CPU River | fugaxml uses N times less CPU than CapyMOA | fugaxml uses N times less CPU than River | Busy cores (fugaxml / CapyMOA) | Max RSS fugaxml | Max RSS CapyMOA | Max RSS River |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| rbf20 | Naive Bayes | 1 | 0.52 s | 3.52 s | 21.8 s | 6.7 | 41.8 | 1.00 / 1.62 | 133 MiB | 618 MiB | 407 MiB |
| rbf20 | Hoeffding Tree | 1 | 0.55 s | 4.40 s | 15.5 s | 8.0 | 28.0 | 1.00 / 1.56 | 134 MiB | 594 MiB | 412 MiB |
| rbf20 | OzaBag (10 models) | 1 | 1.12 s | 7.64 s | 75.6 s | 6.8 | 67.5 | 1.00 / 1.32 | 134 MiB | 614 MiB | 316 MiB |
| rbf20 | ARF (100 trees) | 1 | 25.7 s | 135.1 s | 122.9 s | 5.3 | 4.8 | 1.00 / 1.18 | 134 MiB | 1,162 MiB | 279 MiB |
| rbf20 | ARF (100 trees) | 4 | 27.5 s | 155.7 s | – | 5.7 | – | 3.71 / 2.36 | 160 MiB | 1,509 MiB | – |
| sea | Naive Bayes | 1 | 0.10 s | 1.98 s | 14.8 s | 19.3 | 145 | 1.00 / 2.18 | 46 MiB | 771 MiB | 197 MiB |
| sea | Hoeffding Tree | 1 | 0.11 s | 2.12 s | 4.27 s | 19.0 | 38.1 | 1.00 / 2.09 | 44 MiB | 818 MiB | 198 MiB |
| sea | OzaBag (10 models) | 1 | 0.23 s | 1.79 s | 20.1 s | 7.8 | 87.6 | 1.00 / 2.17 | 46 MiB | 767 MiB | 167 MiB |
| sea | ARF (100 trees) | 1 | 6.94 s | 55.7 s | 56.9 s | 8.0 | 8.2 | 1.00 / 1.21 | 88 MiB | 1,312 MiB | 188 MiB |
| sea | ARF (100 trees) | 4 | 7.39 s | 68.3 s | – | 9.2 | – | 3.67 / 2.31 | 144 MiB | 1,707 MiB | – |
| mixed | Naive Bayes | 1 | 0.15 s | 1.35 s | 16.6 s | 8.9 | 110 | 1.00 / 3.39 | 52 MiB | 639 MiB | 235 MiB |
| mixed | Hoeffding Tree | 1 | 0.20 s | 1.51 s | 8.01 s | 7.7 | 40.8 | 1.00 / 3.04 | 52 MiB | 616 MiB | 240 MiB |

* **CPU**: with one algorithm thread fugaxml uses between 5.3 and 19.3 times
  less CPU than CapyMOA and between 4.8 and 145 times less than River. The advantage
  in CPU is larger than in wall-clock time because the JVM uses extra threads: with
  "one thread" CapyMOA keeps 1.2 to 3.4 cores busy; fugaxml and River, 1.00.
* **With 4 threads on ARF** fugaxml keeps 3.7 cores busy and uses 7 % more
  total CPU than with one (27.5 s versus 25.7 s on `rbf20`) in exchange for
  taking 3.5 times less time; CapyMOA keeps 2.3 cores busy and uses 5.7–9.2 times more
  CPU than fugaxml.
* **Memory**: 44–134 MiB peak versus 594–1,312 MiB for CapyMOA and
  167–412 MiB for River, with one thread. Most of fugaxml's RSS is
  the loaded dataset itself; the 100-tree ARF model takes 34–48 MiB and
  a Hoeffding Tree less than 0.3 MiB. CapyMOA's RSS includes the JVM
  heap, whose maximum size the JVM chooses from the machine's RAM (it was not
  limited with `-Xmx`), and its warm-up evaluation: it is what it takes as
  used by default, not the minimum it could run with.

Limitations of these figures: a single machine (virtual and shared), synthetic
data, River with a single repetition, and seeds not comparable across
languages (ensembles are compared by means). Training and prediction
separately were measured only for the Hoeffding Tree, and in CapyMOA and River
by calling instance by instance from Python.

## Structure

```
crates/fugaxml/        core (src/), tests (tests/), benches/, examples/, CLI (src/bin/)
crates/fugaxml-py/     PyO3 bindings (native module fugaxml._core)
crates/fugaxml-wasm/   WebAssembly bindings and the npm package (build.sh, npm/, test/)
python/fugaxml/        Python package: array API and high-level API
python/tests, python/examples
benchmarks/                run_one.py, compare.py, README.md, results/<tag>/
docs/DECISIONS.md
docs/playground/           the playground of the documentation
.github/workflows/wheels.yml
```

## Acknowledgements

This project is inspired by **[CapyMOA](https://capymoa.org)** and would not
exist without it. We reproduce its Python API (schemas, streams,
`prequential_evaluation`, model names and parameters) so that switching
between the two libraries only takes changing the imports, and its Python
code (BSD-3) is the basis of several of our modules. Its results have also
been the reference against which every algorithm here was measured. Thanks to
its authors and to the CapyMOA community.

Thanks as well to:

* **[MOA](https://moa.cms.waikato.ac.nz)** (Massive Online Analysis, University
  of Waikato), where many of the stream-learning algorithms reimplemented here
  were first implemented, and which remains the reference standard of the
  field.
* **[River](https://riverml.xyz)**, for showing that online learning in Python
  can be pleasant to use, and for serving as a point of comparison.
* The authors of the papers each algorithm is based on, cited in the
  documentation of each module and in [`docs/DECISIONS.md`](https://github.com/joseEnrique/fugaxml/blob/main/docs/DECISIONS.md).

This project is not affiliated with or endorsed by CapyMOA, MOA or River.

## Changelog

What changed in each version is in
[CHANGELOG.md](https://github.com/joseEnrique/fugaxml/blob/main/CHANGELOG.md).

## License

GNU General Public License v3.0 or later (`GPL-3.0-or-later`); full text in
[`LICENSE`](https://github.com/joseEnrique/fugaxml/blob/main/LICENSE). Some parts port code from CapyMOA (BSD-3) and from the
`rrcf` package (MIT); their copyright notices are in
[`THIRD_PARTY_NOTICES`](https://github.com/joseEnrique/fugaxml/blob/main/THIRD_PARTY_NOTICES).
