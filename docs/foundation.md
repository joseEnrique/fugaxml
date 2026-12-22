# FugaxML Foundation

Pretrained foundation models as encoders for online learners. Two backends
run the model:

- **torch**: PyTorch with the official `chronos-forecasting` package. The
  faster one, batched, CPU or GPU. Python only.
- **candle**: Rust, built into FugaxML. Nothing to install, works from Rust
  without Python, CPU only.

In Python the default is `backend="auto"`: torch when it is installed,
candle otherwise. Both give the same embeddings (within 1e-4).

This page describes what is implemented and tested. Planned work is listed
under [Roadmap](#roadmap) and nowhere else.

## What there is, and how far each part has been checked

"Measured" means run with real pretrained models on data, with a report;
"tested" means covered by the test suite on small test models.

| Capability | Guide | Status |
|---|---|---|
| Embeddings and online transfer learning | this page | measured (CPU and GPU) |
| Online adaptation: head, LoRA, replay, distillation | this page | measured |
| Drift-aware adaptation, adapters per concept, label-free drift signals | this page | measured |
| Tabular models in context (TabICL, TabPFN): classification | [tabular](foundation-tabular.md) | measured |
| Tabular models in context: regression with a drift detector | [tabular](foundation-tabular.md) | measured with TabICLRegressor and TabPFNRegressor (v2 weights) |
| Saving a learner, a forecaster or an AutoML selection and resuming it | [checkpoints](foundation-checkpoints.md) | tested: equal to an uninterrupted run, bit for bit on CPU |
| Evaluation in blocks; delayed, unordered and missing labels; delays measured in time | [evaluation protocols](evaluation-protocols.md) | tested |
| Forecasting value by value; several variables, covariates, missing values | [forecasting](foundation-forecasting.md) | measured |
| Online adaptation of the forecaster, alone or with covariates and several variables | [forecasting](foundation-forecasting.md) | measured; it pays where the series changes or a covariate carries the answer, not on ETTh1 |
| Irregular observations on a grid (`frequency`, timestamps) | [forecasting](foundation-forecasting.md#timestamps-and-irregular-sampling) | measured on ETTh1 observed at random times, frozen models |
| Embeddings of series with gaps (`missing="mask"` or `"ffill"`) | [forecasting](foundation-forecasting.md#series-of-different-lengths-and-gaps-in-embeddings) | measured on two datasets, four families |
| Multi-label classification: binary relevance, classifier chains and their ensembles, foundation learners | [multi-label](multi-label.md) | measured on five public datasets and PTB-XL |
| Several variables per window in the learners (`variates`, `joint`), of the same or of different lengths | [this page](#several-variables-per-window) | measured on PTB-XL and two UEA datasets |
| Choosing among configurations on the stream (AutoML) | [AutoML](foundation-automl.md) | measured |
| Loaders for TimesFM, MOMENT and four text encoders (long texts in pieces); forecasts and forecast adaptation from custom models | [custom models](foundation-custom-models.md) | measured on GPU |
| Shrinking the head at a drift (`"shrink_head"`) | this page | measured on four families and three real datasets with renamed labels; off by default |
| Adaptive-rank LoRA, Learning without Forgetting with a teacher, calibration drift signal | [research report](reports/2026-12-10-foundation-research.md) | experimental, no gain measured: scripts and results only, not in the API |

## Quick start

```python
import numpy as np
from fugaxml.foundation import FoundationModel, OnlineTransferLearner
from fugaxml.classifier import AdaptiveRandomForestClassifier
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream

encoder = FoundationModel.from_pretrained("amazon/chronos-t5-tiny")  # 33 MB, downloaded once

# Each instance is a window of a time series; the class is its waveform.
rng = np.random.default_rng(1)
t = np.arange(64)
y = rng.integers(0, 2, 500)
X = np.where(y[:, None] == 1, np.sin(t / 3 + rng.uniform(0, 6, (500, 1))), 0.02 * t) + rng.normal(0, 0.1, (500, 64)) + 5

stream = NumpyStream(X, y)
learner = OnlineTransferLearner(stream.get_schema(), encoder, AdaptiveRandomForestClassifier)
results = prequential_evaluation(stream, learner)   # test-then-train
print(results.cumulative.accuracy())
```

From Rust:

```rust
use fugaxml::{Classifier, NaiveBayes};
use fugaxml_foundation::{from_pretrained, FoundationModel, LoadOptions, TransferClassifier};
use std::sync::Arc;

let encoder: Arc<dyn FoundationModel> = Arc::from(from_pretrained("amazon/chronos-t5-tiny", &LoadOptions::default())?);
let mut model = TransferClassifier::new(encoder, 64, 2, false, |schema| Ok(NaiveBayes::new(schema)))?;
// `model` is a `fugaxml::Classifier`: learn, predict, test_then_train.
```

A complete program: `cargo run --release -p fugaxml-foundation --example transfer`.

## Installation

- Python, PyTorch backend: `pip install "fugaxml[foundation]"` installs
  `chronos-forecasting` and with it PyTorch (about 800 MB).
- Python, Rust backend: `pip install fugaxml` is enough. It is compiled into
  the normal wheel, which grows from 2.7 MB to 5.3 MB of native code on Linux
  x86_64 and pulls in no new Python dependency.
- Rust: add the crate `fugaxml-foundation` next to `fugaxml`. It is a separate
  crate, so `fugaxml` itself gains no dependency. Its `hub` feature (on by
  default) downloads from the Hugging Face Hub; without it only local
  directories load.

Version 0.4.0 has wheels for Linux (x86_64 and aarch64, glibc and musl),
macOS (x86_64 and arm64) and Windows x64, and contains everything this
page describes; see [what a release checks](#what-a-release-checks).

Optional packages, with the versions everything here was verified with:
`chronos-forecasting` 3.0.0, `torch` 2.11 (GPU) and 2.15 (CPU),
`transformers` 5.27, `tabicl` 2.2.1, `tabpfn` 10.3.0 with scikit-learn 1.9,
`momentfm` 0.1.4.

## Architecture

```
crates/fugaxml             classical online learning (no new dependency)
crates/fugaxml-foundation  depends on fugaxml and on Candle
    lib.rs       FoundationModel, Embedder, Forecaster: the public traits
    registry.rs  finds and verifies model files, picks the architecture
    chronos.rs   Chronos-T5 on Candle
    transfer.rs  TransferClassifier, TransferRegressor
crates/fugaxml-py          Python bindings; Cargo feature `foundation`
python/fugaxml/foundation
    __init__.py    FoundationModel (both backends), OnlineTransferLearner
    continual.py   OnlineAdapterLearner, DriftAwareFoundationLearner (PyTorch)
    adapters.py    LoRA
    replay.py      ReservoirReplay, FIFOReplay, ClassBalancedReplay
```

- **Capabilities are separate traits.** A model implements `Embedder`,
  `Forecaster` or both, and `as_embedder()` / `as_forecaster()` discover them.
- **No tensor type is public.** Inputs and outputs are `f64` slices (NumPy
  arrays in Python, borrowed without copying). Candle stays inside
  `chronos.rs`, so another backend would be another model module.
- **Adding an architecture** is one entry in `registry::ARCHITECTURES`: a
  function that recognises the `config.json` and one that loads the files.
- **Concurrency.** Models are `Send + Sync`; calls on one model are serialised
  by an internal lock. The Python methods release the GIL.

## Supported models

| Family | Models | Backends | Context | Forecast | Adaptation |
|---|---|---|---|---|---|
| Chronos-T5 | `amazon/chronos-t5-tiny`, `-mini`, `-small` | torch, candle | 512 | sample paths, 64 steps | LoRA and head (torch) |
| Chronos-Bolt | `amazon/chronos-bolt-tiny`, `-mini`, `-small` | torch | 2,048 | quantiles 0.1 to 0.9, 64 steps | LoRA and head |
| Chronos-2 | `autogluon/chronos-2-small`, `amazon/chronos-2` | torch | 8,192 | quantiles 0.01 to 0.99, 1,024 steps | LoRA and head |
| Chronos-3 | `amazon/chronos-3-tiny`, `-mini`, `-small` | torch | 32,768 | quantiles 0.001 to 0.999, 1,024 steps | LoRA and head |

All are time-series models under Apache-2.0, load at a pinned revision, and
are covered by the tests that run with `FUGAXML_NETWORK_TESTS=1`. Larger
sizes (`base`, `large`) use the same code and load by id, but have not been
tested, so they are not listed as supported. TimesFM 2.5 and MOMENT have
ready loaders (`load_timesfm`, `load_moment`), Timestral has one
(`load_timestral`, [measured here](reports/2026-12-21-foundation-timestral.md)), and so have four text
encoders (`load_text_encoder`), all verified on GPU; TabPFN and TabICL are used
through `OnlineInContextLearner`; Moirai has no loader because its weights
are under a non-commercial licence (CC BY-NC 4.0). A PyTorch encoder of any library can be wrapped with
`from_torch` (see "Any PyTorch model").

`model.capabilities` lists what a loaded model can do: `"embedding"`,
`"forecasting"`, `"adaptation"` (its encoder can be trained, PyTorch
backend) and `"forecast_adaptation"` (its forecasts can be trained:
Chronos-Bolt, Chronos-2 and Chronos-3).

What differs between families is small. Chronos-T5 reads one token per value
and samples its forecast. The other three read the series in patches of 16
values and predict quantiles in one pass. The embedding is always the mean of
the encoder output over the positions that the official `embed` returns, and
it equals that mean exactly (difference 0 for every model below). Only
Chronos-T5 has a Candle implementation: `backend="candle"` raises an error
for the others.

Each instance is one series of one variable. Chronos-2 and Chronos-3 can
also read several related series and covariates together (and Chronos-3,
text); that is not used here, and LoRA is applied to their attention over
time only, not to their attention over a group of series.

Measured on the four synthetic streams of the
[transfer report](reports/2026-12-08-foundation.md) (3,000 windows of 64
values, seed 1, CPU with 4 threads, one run; `reports/foundation/bench_models.py`,
raw output in `results_models.json`). "Frozen + ARF" is the range of
prequential accuracy over the four streams with an Adaptive Random Forest on
the embeddings; "Adapted" is `DriftAwareFoundationLearner` (continuous, LoRA
rank 8, default learning rates) on the abrupt stream; times are milliseconds
per window.

| Model | Parameters | Embedding | Frozen + ARF | Adapted | Embed, one window | Embed, batched | Training step |
|---|---|---|---|---|---|---|---|
| `amazon/chronos-t5-tiny` | 8.4 M | 256 | 96.6 to 99.0 | 92.0 | 6.6 | 4.46 | 18.7 |
| `amazon/chronos-t5-mini` | 20.5 M | 384 | 96.4 to 98.6 | 92.4 | 12.9 | 9.99 | 42.0 |
| `amazon/chronos-t5-small` | 46.2 M | 512 | 96.8 to 99.4 | 93.8 | 27.7 | 22.94 | 95.7 |
| `amazon/chronos-bolt-tiny` | 8.7 M | 256 | 92.0 to 94.8 | 80.1 | 2.1 | 0.36 | 1.6 |
| `amazon/chronos-bolt-mini` | 21.2 M | 384 | 91.8 to 94.6 | 84.3 | 3.5 | 0.79 | 3.4 |
| `amazon/chronos-bolt-small` | 47.7 M | 512 | 92.8 to 95.2 | 87.3 | 6.6 | 1.98 | 7.7 |
| `autogluon/chronos-2-small` | 27.9 M | 512 | 96.4 to 97.3 | 94.4 | 11.1 | 3.28 | 13.6 |
| `amazon/chronos-2` | 119.5 M | 768 | 96.1 to 97.1 | 95.1 | 39.0 | 13.33 | 57.2 |
| `amazon/chronos-3-tiny` | 24.7 M | 384 | 95.8 to 97.0 | 67.6 | 8.6 | 1.97 | 7.4 |
| `amazon/chronos-3-mini` | 46.4 M | 512 | 96.0 to 97.6 | 92.5 | 14.5 | 4.22 | 16.7 |
| `amazon/chronos-3-small` | 155.6 M | 768 | 96.6 to 98.3 | 67.9 | 44.5 | 17.22 | 69.7 |

What these numbers say, for windows of 64 values:

- As frozen encoders every family is within a few points: 96 to 99 % for
  Chronos-T5, Chronos-2 and Chronos-3, 92 to 95 % for Chronos-Bolt. A larger
  model of the same family does not help on these streams.
- Chronos-Bolt is the fastest by far (3 times Chronos-T5 per window, 12 times
  in batches) and the least accurate. A window of 64 values is only 4 patches.
- Online adaptation reaches 92 to 95 % for Chronos-T5, Chronos-2 and
  Chronos-3 mini, and 80 to 87 % for Chronos-Bolt. For Chronos-3 it is not
  stable after a drift: tiny gets 68 % on CPU and on GPU, and small 68 % on
  CPU but 92 % on GPU, where only rounding differs. We have not found the
  cause. A frozen Chronos-3 with a FugaxML classifier on top has no such
  problem, and for every other model CPU and GPU agree within 0.1 points.
- Chronos-3 diverges with a LoRA learning rate of 1e-3 (the value used for
  Chronos-T5 in the adaptation report); the default, 1e-4, is stable.

What testing against the reference means for Chronos-T5: for a fixed series, the token ids, the scale,
the encoder output and the decoder logits (first step, and fourth step through
the key-value cache) equal those of the reference implementation within
1e-4 (embeddings) and 2e-3 (logits). Forecast samples are not identical to the
reference because the random number generators differ; they are reproducible
for a given seed.

## Backend

| | torch (PyTorch 2.15, chronos-forecasting 3.0) | candle (Candle 0.11) |
|---|---|---|
| Available from | Python | Python and Rust |
| Inference on CPU | yes | yes |
| CUDA | `device="cuda"` (or `"cuda:1"`); validated on two NVIDIA cards, see `reports/2026-12-09-foundation-gpu.md` | no |
| MPS | `device="mps"` is passed to PyTorch; not tested | no |
| Batched embedding | yes, 64 rows per pass | no, one row per pass |
| Embedding, 4 threads, per window of 64 | 8.0 ms one by one, 4.2 ms in batches | 13.7 ms |
| Forecast longer than `prediction_length` | yes | no |
| Weights checked against a SHA-256 | no (Hugging Face cache) | yes |
| Same seed gives the same forecast | yes (sets PyTorch's global seed) | yes |
| Training (head and LoRA adapters) | yes | no |

The forecasts of the two backends for one seed differ, because their random
number generators differ.

## Loading models

```python
FoundationModel.from_pretrained(
    "owner/name" or "/path/to/dir",   # a directory holds config.json and model.safetensors
    revision=None,    # Hub commit; known models are pinned to a tested commit
    sha256=None,      # expected hash of the weights; known models have it built in
    cache_dir=None,   # default $FUGAXML_CACHE, else ~/.cache/fugaxml
    offline=False,    # or HF_HUB_OFFLINE=1: never use the network
    backend="auto",   # "torch", "candle" or "auto"
    device="cpu",     # "cuda" or "mps" with torch
)
```

`model.info` gives the id, revision, architecture, licence (only when it was
verified by hand), SHA-256 of the weights, parameter count, embedding size,
context length, backend and capabilities. `HF_TOKEN` is sent for private
models. With torch the files live in the Hugging Face cache, `sha256` is not
available and `cache_dir` is passed to Hugging Face.

An unknown model without `revision` loads from `main` and is cached under
that name: it is not reproducible and the cache is never refreshed. Pin a
commit hash.

## Any PyTorch model

`from_pretrained` covers the families above. Any other PyTorch encoder
(TimesFM, MOMENT, PatchTST, a network of your own) is wrapped with
`from_torch`, and every learner of this package then works with it:

```python
model = FoundationModel.from_torch(net, encode, embedding_dim=512, name="my-model")
```

`encode` is a function you write, from a float32 tensor `(rows, length)` to
`(rows, embedding_dim)` or `(rows, positions, embedding_dim)`.
[Using your own pretrained model](foundation-custom-models.md) explains it
step by step, with complete recipes for TimesFM, MOMENT and PatchTST, the
common mistakes and what we measured with them. The same page covers the
ready loaders `load_timesfm` and `load_moment`, and the optional `forecast`
function that gives a custom model forecasting.

## Tabular models

TabPFN and TabICL are a different kind of model: they are not adapted, they
read labelled rows as context. `OnlineInContextLearner` manages that context
on a stream, for classification and regression, with an optional drift
detector, block evaluation and checkpoints. See
[Tabular foundation models on a stream](foundation-tabular.md).

## Online transfer learning

`OnlineTransferLearner(schema, encoder, estimator, normalize=False)` embeds
each instance and passes the embedding to `estimator`, any FugaxML classifier
or regressor class. Only that model learns. It has `train`, `predict`,
`predict_proba`, `save` and `load`, and `prequential_evaluation` accepts it.
An instance that is predicted and then learned is embedded once.

Because the encoder is frozen and embeds each instance on its own, embedding
the whole stream first gives the same result and runs the evaluation loop in
Rust:

```python
embedded = NumpyStream(encoder.embed(X), y)
results = prequential_evaluation(embedded, AdaptiveRandomForestClassifier(embedded.get_schema()))
```

`save` stores the online model in full and the encoder as its id, revision
and weights hash; `load` fetches the encoder again from the cache or the Hub.

## Continual adaptation (PyTorch backend)

`OnlineAdapterLearner` trains a linear head on the encoder and, with
`adapter=LoRA(...)`, low-rank adapters inside its attention layers. The
pretrained weights are never changed.

```python
from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner

model = FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch")
learner = OnlineAdapterLearner(
    stream.get_schema(), model,
    adapter=LoRA(rank=8, alpha=16, dropout=0.0, target_modules=("q", "v")),
    head_learning_rate=None,   # head; None sets it from the scale of the embeddings
    head_learning_rate=0.2,    # head
    update_every=32,           # one optimisation step per 32 instances
    replay_buffer_size=1024,   # reservoir; 0 disables replay
)
for instance in stream:
    prediction = learner.predict(instance)   # never learns
    learner.train(instance)                  # stores; steps every 32
learner.flush()                              # step now on what is waiting
learner.save_adapter("adapter.pt")           # head and adapters only
```

- **When the weights move** is explicit: `train` stores the instance, and
  every `update_every` instances one step runs on them plus
  `replay_ratio` times as many replayed instances. `accumulate=k` sums the
  gradients of `k` steps before moving the weights. `gradient_clip` bounds
  the gradient norm.
- **Memory is bounded** by `update_every` waiting instances plus the replay
  capacity.
- **Replay buffers** (`fugaxml.foundation.replay`): `ReservoirReplay`,
  `FIFOReplay`, `ClassBalancedReplay`; pass one as `replay=`.
- **Telemetry** (`learner.telemetry`): steps, weight moves, last loss, last
  gradient norm, size of the last weight change, seconds spent in steps,
  trainable parameter count.
- **Labels that arrive late**: call `predict` when the instance arrives and
  `train` when its label does; `train` does not depend on a previous
  `predict`. `DelayedLabels` keeps track of the pending observations and
  scores the original predictions
  ([evaluation protocols](evaluation-protocols.md)).
- **Batches**: `predict_batch(X)` and `predict_proba_batch(X)` predict many
  windows in one call; `prequential_evaluation(..., batch_size=N)` uses them.
- **Saving**: `save_adapter(path)` and `load_adapter(path)` handle the
  trained weights only (head and adapters), for a learner built with the
  same model, schema and adapter settings. `save_checkpoint(path)` and
  `from_checkpoint(path)` save and restore everything, so that learning
  continues as if it had not stopped
  ([checkpoints](foundation-checkpoints.md)).
- Classification, regression (the target is standardised with running
  statistics) and [multi-label classification](multi-label.md). Not
  thread-safe.
- **One learner per loaded model.** The adapters are inserted into the model
  object, so a second learner on the same object is refused; call
  `from_pretrained` again for each learner.

### Drift-aware adaptation

`DriftAwareFoundationLearner` adds a drift detector and a policy that decides
when steps run:

```python
from fugaxml.drift.detectors import ADWIN
from fugaxml.foundation import DriftAwareFoundationLearner

model = FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch")  # a fresh model
learner = DriftAwareFoundationLearner(
    stream.get_schema(), model, ADWIN(),
    adaptation_policy="hybrid",                       # continuous, periodic, drift_triggered, hybrid
    on_drift=("clear_replay", "boost_learning_rate"), # also: reset_head, shrink_head, extra_steps, switch_adapter, consolidate
    adapter=LoRA(rank=8),
)
```

- The detector is fed the prediction error of each trained instance. With
  `signal="confidence"` it is fed one minus the top class probability, and
  with `signal="embedding"` the distance of the instance's embedding from the
  mean embedding so far; neither needs a label.
- `continuous` steps on every microbatch; `periodic` every `period`
  instances; `drift_triggered` during `warmup` and for `adaptation_window`
  instances after each detection; `hybrid` is periodic plus that window.
- `observe(instance)` is `predict` for an instance whose label will come
  later or never: a label-free signal is given to the detector at once.
- "boost_learning_rate" multiplies the head's learning rate; the adapters
  keep theirs. Boosting both made Chronos-3 unstable after a drift
  ([report](reports/2026-12-10-foundation-chronos3.md)). On a stream whose
  labels are renamed, adding "reset_head" to the actions was the best of
  the options measured there for all four models. "shrink_head" (the head
  is multiplied by `head_shrink`, 0.1 by default) recovers almost as fast
  and loses much less when the detector fires without a real change
  ([research report](reports/2026-12-10-foundation-research.md)). On three
  real datasets with renamed labels and the four families, either action
  gave 2.6 to 2.9 points more than keeping the head, and the two were
  equal ([report](reports/2026-12-11-foundation-shrink-head.md)); neither
  is in the default, which was not measured to be wrong when only the
  inputs change.
- A detection does only what `on_drift` lists. `learner.events` records each
  detection and its actions, and `telemetry` counts the steps the policy
  skipped, so a policy can be judged by what it cost and what it gained (see
  the [adaptation report](reports/2026-12-09-foundation-adaptation.md)).

### Choosing what to do about forgetting and drift

Each option answers one problem. Start from the problem you have:

| Your stream | Use | How |
|---|---|---|
| Old kinds of input must stay recognised while new ones arrive | Replay (on by default), and distillation on top | `distill=1.0` |
| Memory for only a few dozen replayed instances | The same; distillation matters most there | `replay_buffer_size=32, distill=1.0` |
| The labels of the same inputs change | A drift detector that clears the replay buffer (the default actions) | `DriftAwareFoundationLearner(...)` |
| Concepts come back (seasons, shifts, operating modes) | One set of weights per concept | `on_drift=("switch_adapter", "clear_replay", "boost_learning_rate")` |
| Labels arrive late, rarely, or are unreliable | A drift signal that does not use them | `signal="embedding"` |

Remembering old inputs, with a small buffer and distillation:

```python
learner = OnlineAdapterLearner(
    stream.get_schema(), model, adapter=LoRA(rank=8),
    replay_buffer_size=128,    # instances kept
    distill=1.0,               # also keep the outputs the model gave for them, and stay close to those
)
```

A concept that returns. At each detection the learner stores its current
head and adapter weights, tries the stored sets on the newest instances, and
loads one if it fits better than the current weights:

```python
learner = DriftAwareFoundationLearner(
    stream.get_schema(), model, ADWIN(), "continuous",
    on_drift=("switch_adapter", "clear_replay", "boost_learning_rate"),
    max_adapters=4,            # concepts remembered
    adapter=LoRA(rank=8),
)
...
print(learner.telemetry["switches"], learner.events)   # each event says whether it switched
```

Detecting a change in the inputs without labels. Use it with a head-only
learner (no `adapter`): LoRA moves the embeddings by itself.

```python
learner = DriftAwareFoundationLearner(stream.get_schema(), model, ADWIN(), "continuous", signal="embedding")
```

What we measured with these (Chronos-T5 tiny, three seeds;
[forgetting report](reports/2026-12-09-foundation-forgetting.md)):

- Distillation: accuracy kept on the first task after learning a second one,
  96.9 % to 99.7 % with a buffer of 128 and 93.1 % to 95.6 % with a buffer
  of 32.
- Switching adapters: accuracy in the 300 instances after a concept returns,
  48.8 % to 85.9 %.
- The embedding signal found a change of inputs 68 to 100 instances after it,
  also with random labels, where the error signal found nothing.

On real series (three UCR datasets for forgetting, five for the returning
concept) the same holds with smaller figures: distillation keeps 6 to 21
points more of the first task and costs 1 to 8 on the second; switching
adapters gains 7 to 19 points after the return; the embedding signal found
the change on two datasets of three.

Two more options exist and did not help in that measurement; they are here
for streams where they may:

- `replay=PrioritizedReplay(capacity)` replays the worst-predicted instances
  more often. It kept less of the old task than a plain reservoir.
- `ewc=100.0` with `learner.consolidate()` at the end of a task (or the
  "consolidate" drift action) penalises moving the weights that mattered for
  what was learned so far. It had no effect: after a task learned to zero
  loss, no weight is measured as important.

A replay buffer of your own needs `add(x, y)`, `sample(n)`, `clear()` and
`__len__`.

## Several variables per window

A window can hold several variables (the leads of an ECG, the axes of an
accelerometer): the values of the first, then those of the second, and so
on, all of the same length. `variates=n` tells the learner:

```python
import numpy as np

from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner, OnlineTransferLearner
from fugaxml.stream import NumpyStream

# 600 windows of two sensors, 48 values each. The class is whether the two move together.
rng = np.random.default_rng(0)
t = np.arange(48)
first = np.sin(t / 4 + rng.uniform(0, 6, (600, 1))) + rng.normal(0, 0.1, (600, 48))
y = rng.integers(0, 2, 600)
second = np.where(y[:, None] == 1, first, -first) + rng.normal(0, 0.1, (600, 48))
X = np.hstack([first, second])                      # an instance: the 48 values of one sensor, then those of the other
schema = NumpyStream(X, y).get_schema()


def load(model_id="autogluon/chronos-2-small"):
    return FoundationModel.from_pretrained(model_id, backend="torch")


print(load().embed(X[:3], variates=2).shape)        # two embeddings side by side per window
for name, learner in {
    "frozen, each sensor on its own": OnlineTransferLearner(schema, load(), HoeffdingTree, variates=2),
    "frozen, encoded jointly": OnlineTransferLearner(schema, load(), HoeffdingTree, variates=2, joint=True),
    "LoRA, encoded jointly": OnlineAdapterLearner(schema, load(), adapter=LoRA(rank=4), variates=2, joint=True),
}.items():
    print(f"{name:32s} {prequential_evaluation(NumpyStream(X, y), learner).cumulative.accuracy():.1f}")
```

```text
(3, 1024)
frozen, each sensor on its own   61.3
frozen, encoded jointly          99.0
LoRA, encoded jointly            91.5
```

- Each variable goes through the encoder and the learner reads their
  embeddings side by side (`n * embedding_dim` numbers). This works with
  every model.
- `joint=True` (Chronos-2 and Chronos-3) lets the variables attend to each
  other inside the encoder, as when those models forecast several
  variables. In the example the class is how the two sensors relate, which
  no sensor shows alone, so only the joint encoding finds it.
- `model.embed(x, variates=n, joint=...)`, `OnlineTransferLearner`,
  `OnlineAdapterLearner` and `DriftAwareFoundationLearner` take the two
  options, for classification and multi-label (measured) and for
  regression (same code, not measured). Checkpoints keep them.
- Memory and time grow with `n`: every variable is a series through the
  encoder. If a step does not fit, lower `update_every`.

### Variables of different lengths

Sensors sampled at different rates give variables of different lengths.
`variates` then takes the length of each:

```python
import numpy as np

from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner, OnlineTransferLearner
from fugaxml.stream import NumpyStream

# As above, but the second sensor reports every other step: 48 values of one, then 24 of the other.
rng = np.random.default_rng(0)
t = np.arange(48)
first = np.sin(t / 4 + rng.uniform(0, 6, (600, 1))) + rng.normal(0, 0.1, (600, 48))
y = rng.integers(0, 2, 600)
second = (np.where(y[:, None] == 1, first, -first) + rng.normal(0, 0.1, (600, 48)))[:, ::2]
X = np.hstack([first, second])
schema = NumpyStream(X, y).get_schema()


def load():
    return FoundationModel.from_pretrained("autogluon/chronos-2-small", backend="torch")


print(load().embed(X[:3], variates=[48, 24]).shape)
for name, learner in {
    "frozen, each sensor on its own": OnlineTransferLearner(schema, load(), HoeffdingTree, variates=[48, 24]),
    "frozen, encoded jointly": OnlineTransferLearner(schema, load(), HoeffdingTree, variates=[48, 24], joint=True),
    "LoRA, encoded jointly": OnlineAdapterLearner(schema, load(), adapter=LoRA(rank=4), variates=[48, 24], joint=True),
    "LoRA in the mixing layers too": OnlineAdapterLearner(schema, load(), adapter=LoRA(rank=4, mixing_layers=True), variates=[48, 24], joint=True),
}.items():
    print(f"{name:32s} {prequential_evaluation(NumpyStream(X, y), learner).cumulative.accuracy():.1f}")
```

```text
(3, 1024)
frozen, each sensor on its own   59.2
frozen, encoded jointly          98.8
LoRA, encoded jointly            91.7
LoRA in the mixing layers too    91.8
```

- On sensors with rates of their own (accelerometers at 100 values per
  second and a heart rate at about 9, PAMAP2), the slow variable given at
  its own rate scored the same as held up to the fast rate, so it needs
  no preparation; it also added nothing to the accelerometers there
  ([report](reports/2026-12-11-foundation-variates.md#different-rates-at-the-source)).
- `variates=[48, 24]`: an instance is the 48 values of the first variable,
  then the 24 of the second. The lengths must add up to the instance.
- Each on its own works with every model: a variable is embedded as a
  series of its length.
- With `joint=True` the variables are taken to cover the same span of
  time: each value of a slower one is repeated up to the rate of the
  fastest, as is usually done with sensors at several rates. If yours do
  not (a shorter history at the same rate), pad them with NaN yourself
  and pass `missing="mask"`.
- `LoRA(mixing_layers=True)` also adapts the layers in which the variables
  attend to each other (Chronos-2 and Chronos-3). It is off by default.
- Measured: with some variables at a quarter of the rate, accuracy stayed
  within 1.7 points of having them whole; adapters in the mixing layers
  added 0.1 to 2.1 points. Each on its own costs one pass through the
  model per length.

Measured on PTB-XL (macro-F1 with LoRA, one lead / three / twelve):
Chronos-Bolt tiny 36.7 / 37.6 / 40.7, Chronos-2 small 37.3 / 41.2 / 51.2,
Chronos-3 tiny 42.2 / 45.6 / 48.6; and on two UEA datasets accuracy rose by
14 to 23 points from the first variable to all. Joint encoding added 0.1
to 1.8 points in 13 comparisons of 15. See the
[report](reports/2026-12-11-foundation-variates.md).

### The level of the values: `statistics`

The models scale every series before reading it. They see its shape, not
its level: a heart rate of 60 and one of 150, both steady, look the same.
When the level or the spread of the values tells the classes apart, give
it back to the learner with `statistics`:

```python
import numpy as np

from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner, OnlineTransferLearner
from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
t = np.arange(64)
y = rng.integers(0, 3, 900)                                    # resting, walking, running
pace = np.array([0.0, 1.0, 1.0])[y, None]                      # walking and running move alike...
level = np.array([60.0, 90.0, 150.0])[y, None]                 # ...and differ in the heart rate
motion = pace * np.sin(t / 3 + rng.uniform(0, 6, (900, 1))) + rng.normal(0, 0.3, (900, 64))
heart = level + rng.normal(0, 8, (900, 1)) + rng.normal(0, 1, (900, 64))
X = np.hstack([motion, heart])
schema = NumpyStream(X, y).get_schema()


def load():
    return FoundationModel.from_pretrained("amazon/chronos-bolt-tiny", backend="torch")


for name, learner in {
    "frozen": OnlineTransferLearner(schema, load(), HoeffdingTree, variates=2),
    "frozen, statistics=8": OnlineTransferLearner(schema, load(), HoeffdingTree, variates=2, statistics=8),
    "LoRA": OnlineAdapterLearner(schema, load(), adapter=LoRA(rank=4), variates=2),
    "LoRA, statistics=8": OnlineAdapterLearner(schema, load(), adapter=LoRA(rank=4), variates=2, statistics=8),
}.items():
    print(f"{name:22s} {prequential_evaluation(NumpyStream(X, y), learner).cumulative.accuracy():.1f}")
```

```text
frozen                 63.9
frozen, statistics=8   98.8
LoRA                   62.0
LoRA, statistics=8     91.7
```

- `statistics=k`: each variable is cut into `k` pieces, and the mean, the
  standard deviation, the minimum and the maximum of each piece are
  computed on the values as they come: `4 * k` numbers per variable. `0`
  (the default) is none; `1` takes the window whole.
- With a frozen model (`OnlineTransferLearner`) they go to the classifier
  next to the embedding. This is the recipe of the paper
  "Pre-trained Forecasting Models: Strong Zero-Shot Feature Extractors for
  Time Series Classification" ([arXiv 2510.26777](https://arxiv.org/abs/2510.26777)),
  which uses 8 pieces.
- With an adapted model (`OnlineAdapterLearner` and
  `DriftAwareFoundationLearner`) they are scaled by their running mean and
  deviation and go through a small network (one hidden layer of 32) whose
  outputs are added to those of the head. This part is ours: the paper
  keeps the model frozen. Checkpoints include it, and `reset_head` and
  `shrink_head` treat its last layer as part of the head.
- Leave it off when the level is noise for the task: sensors with
  different calibrations, people with different resting heart rates.
- Not with `missing="mask"` or `"ffill"`: the statistics need every value.

What was measured, and against the statistics without any model, is in
the [report](reports/2026-12-21-foundation-statistics.md).

## Forecasting

```python
past = 20 + 5 * np.sin(np.arange(96) / 6)
paths = encoder.forecast(past, prediction_length=12, num_samples=20, seed=1)  # (20, 12)
median = np.median(paths, axis=0)
low, high = np.quantile(paths, [0.1, 0.9], axis=0)
```

`forecast_quantiles` works for every model and is the only forecast of
Chronos-Bolt, Chronos-2 and Chronos-3, which predict quantiles directly (no
sampling, so `num_samples` and `seed` are not used; the levels must be within
the range the model was trained on, 0.1 to 0.9 for Bolt):

```python
bolt = FoundationModel.from_pretrained("amazon/chronos-bolt-tiny")
low, median, high = bolt.forecast_quantiles(past, prediction_length=12, quantile_levels=(0.1, 0.5, 0.9))
```

For Chronos-T5 it returns the quantiles of the sample paths of `forecast`.

The model reads only `past` (its last `context_length` values), so nothing
after it can leak into the forecast.

[Forecasting a series as it arrives](foundation-forecasting.md) covers the
rest: `OnlineForecaster` (a forecast kept up to date value by value, frozen
or adapted online, with a checkpoint), rolling-origin evaluation, several
variables and covariates with Chronos-2 and Chronos-3, observations at
irregular times, missing values (`missing="mask"` or `"ffill"`) and series
of different lengths.

## Choosing a configuration automatically

`FoundationAutoML` is a learner that tries several configurations (encoder,
head, adapter, replay, drift policy, tabular context) on the stream and
keeps the one that predicts best, within budgets of time, memory and number
of candidates. See [AutoML for foundation models](foundation-automl.md).

## Known limitations

- Everything that trains, and several variables, covariates and masks of
  missing values, need the PyTorch backend. The Candle backend runs
  Chronos-T5 inference only, rejects NaN unless `missing="ffill"`, forecasts
  one series per forward pass on CPU, and is about 2 times slower than torch
  on the machine we measured (see the [report](reports/2026-12-08-foundation.md)).
  In Rust the transfer wrappers skip an instance with NaN and count it in
  `skipped()`.
- Chronos-Bolt, Chronos-2 and Chronos-3 give quantiles, not sample paths
  (`forecast` raises; use `forecast_quantiles`), for at most
  `prediction_length` steps.
- Several variables in a window must have the same length. With
  `joint=True` the adapters still go into the layers that read one series
  only. Covariates are for forecasts only.
- Adapting the forecaster: LoRA in the encoder, not for Chronos-T5.
  Several variables and covariates need Chronos-2 or Chronos-3; a custom
  model brings its own loss and takes one variable.
- Irregular observations are put on a grid whose step you choose; no model
  here reads time itself.
- Masks in embeddings need the PyTorch backend and a Chronos model.
- The text encoder reads token ids: an instance is one text, cut to a fixed
  number of tokens or into a fixed number of pieces that are encoded apart.
  Four small encoders were tested, on English streams.
- The default head learning rate is set from the scale of the embeddings at
  the first step (see `OnlineAdapterLearner`). The adaptation report was
  measured with it fixed at 0.2; pass `head_learning_rate=0.2` to reproduce
  it exactly.
- Checkpoints hold pickled objects: load only files you trust. On GPU a
  resumed run is not guaranteed to be bitwise equal to an uninterrupted one.
- The embedding is the mean of the encoder output. Chronos divides a window
  by its mean absolute value, so the embedding describes the shape of the
  window and not its level.
- Candle 0.11 scales T5 logits by `sqrt(d_model)` where T5 divides by it.
  `chronos.rs` undoes this; the reference tests fail if Candle changes it.
- Anomaly detection has no dedicated support. An anomaly detector can be
  run on `encoder.embed(X)`.

## Tests

- `cargo test --release -p fugaxml-foundation` and
  `pytest python/tests/test_foundation.py` use a 51 KB randomly initialised
  Chronos-format model (`tests/fixtures/tiny-chronos`) with reference values
  from PyTorch, so they need no download. `tiny-chronos-bolt`, `tiny-chronos-2`
  and `tiny-chronos-3` are the same for the other families (Python tests,
  torch backend).
- With `chronos-forecasting` installed (without it they are skipped):
  `test_foundation_continual.py` (LoRA, replay, microbatches, drift policies,
  full checkpoints against an uninterrupted run, delayed labels),
  `test_foundation_forecasting.py` (forecast adaptation and its causality,
  alone and with covariates and several variables, rolling origins, missing
  values and masked embeddings, lengths, custom forecasts and losses,
  timestamps, checkpoints) and the foundation part of `test_multilabel.py`.
- Without any optional package: `test_evaluation_protocols.py`,
  `test_foundation_automl.py`, `test_foundation_tabular.py` (needs
  scikit-learn), `test_multilabel_learners.py` and the rest of
  `test_multilabel.py`.
- `FUGAXML_NETWORK_TESTS=1` adds the tests of the eleven pretrained models
  (about 1.6 GB of downloads), including Candle against PyTorch for the three
  Chronos-T5 sizes, and the TimesFM, MOMENT and text-encoder loaders (1 GB
  more; `FUGAXML_TEST_DEVICE=cuda` runs them on a GPU).
- `tests/fixtures/make_reference.py` regenerates the reference values.

### What a release checks

The publishing workflow (`.github/workflows/wheels.yml`) does not publish
unless:

1. The whole Python test suite passes with PyTorch (CPU) and
   `chronos-forecasting` installed. It runs with
   `FUGAXML_REQUIRE_FOUNDATION=1`, which makes the run fail if those
   packages are missing instead of skipping the foundation tests. One of
   its tests fails if `CHANGELOG.md` has no dated section for the version
   being released.
2. Every wheel that the workflow can execute installs on a clean machine of
   its platform and passes `python/tests/smoke_wheel.py` (a model on a
   stream, the evaluation loop, the array API, saving and loading, and the
   built-in foundation backend on the test model).

| Platform | Built | Installed and run before publishing |
|---|---|---|
| Linux x86_64, glibc (manylinux 2_17) | yes | yes |
| Linux x86_64, musl (musllinux 1_2) | yes | yes, in an Alpine container |
| Linux aarch64, glibc | yes | yes, on an ARM runner |
| Linux aarch64, musl | yes | no |
| macOS arm64 | yes | yes |
| macOS x86_64 | yes | no |
| Windows x64 | yes | yes |

The PyTorch tests run on Linux x86_64 and CPU. CUDA is not part of any
workflow: the GPU measurements in the reports were run by hand. The
workflow can be run without publishing from the Actions tab
("Run workflow"): the publishing jobs only run for a version tag. These
checks were added after 0.3.0 and run for the first time with 0.4.0; the test
guard and the smoke script were run locally (Linux x86_64) only.

## Roadmap

Not implemented. In the order we would do it:

1. Text: a stream in a language other than English, and larger encoders.
2. Follow-ups of the research report, where its results justify them.
3. `statistics` on more datasets: it was measured on one (PAMAP2), where
   the level carries much of the class.

Considered and left out: covariates when adapting a model that brings its
own loss. No supported model of that kind takes covariates (TimesFM's loss
reads one series).
