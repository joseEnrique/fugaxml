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

Released wheels with foundation models have not been built yet: the first
release that includes this code will be the first build for Windows, macOS
and ARM.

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

| Model | Task | Backends | Embeddings | Forecast | Adaptation |
|---|---|---|---|---|---|
| `amazon/chronos-t5-tiny` (8.4 M parameters, Apache-2.0) | time series | torch, candle | yes | sample paths | LoRA and head (torch) |
| `amazon/chronos-bolt-tiny` (8.7 M parameters, Apache-2.0) | time series | torch | yes | quantiles | LoRA and head |

Both load at a pinned revision. Other sizes of the two families (`mini`,
`small`, `base`, `large`) use the same code and load by id, but have not been
tested, so they are not listed as supported. TimesFM, MOMENT, Moirai, TabPFN,
TabICL and text encoders are not implemented.

Chronos-Bolt reads the series in patches of 16 values instead of one token
per value, with a context of 2,048 values, and predicts nine quantiles in one
pass instead of sampling. Its embedding is the mean of the encoder output over
the patches and its [REG] token. It has no Candle implementation:
`backend="candle"` raises an error for it.

As frozen encoders on the four synthetic streams of the
[transfer report](reports/2026-12-08-foundation.md) (3,000 windows of 64
values, seed 1, 4 CPU threads, one run; `reports/foundation/bench_bolt.py`):

| | Chronos-T5 tiny | Chronos-Bolt tiny |
|---|---|---|
| Accuracy with Adaptive Random Forest (abrupt, gradual, recurring, incremental) | 98.2, 96.6, 96.7, 99.0 | 94.8, 93.3, 92.0, 93.7 |
| Accuracy with Naive Bayes | 58.4, 58.0, 62.0, 58.9 | 55.9, 56.6, 60.0, 59.5 |
| Embedding, one window per call | 6.6 ms | 2.3 ms |
| Embedding, batched, per window | 4.42 ms | 0.35 ms |

On these streams Bolt is about 3 times faster per window and 12 times faster
in batches, and 3 to 5 points less accurate. A window of 64 values is only 4
patches for Bolt; longer windows were not measured.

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
    learning_rate=1e-3,        # adapters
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
  `predict`.
- **Checkpoints**: `save_adapter(path)` writes the head and the adapters;
  `load_adapter(path)` reads them into a learner built with the same model,
  schema and adapter settings.
- Classification and regression (the target is standardised with running
  statistics). Not thread-safe.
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
    on_drift=("clear_replay", "boost_learning_rate"), # also: reset_head, extra_steps
    adapter=LoRA(rank=8),
)
```

- The detector is fed the prediction error of each trained instance, or with
  `signal="confidence"` one minus the top class probability, which needs no
  label.
- `continuous` steps on every microbatch; `periodic` every `period`
  instances; `drift_triggered` during `warmup` and for `adaptation_window`
  instances after each detection; `hybrid` is periodic plus that window.
- A detection does only what `on_drift` lists. `learner.events` records each
  detection and its actions, and `telemetry` counts the steps the policy
  skipped, so a policy can be judged by what it cost and what it gained (see
  the [adaptation report](reports/2026-12-09-foundation-adaptation.md)).

## Forecasting

```python
past = 20 + 5 * np.sin(np.arange(96) / 6)
paths = encoder.forecast(past, prediction_length=12, num_samples=20, seed=1)  # (20, 12)
median = np.median(paths, axis=0)
low, high = np.quantile(paths, [0.1, 0.9], axis=0)
```

`forecast_quantiles` works for every model and is the only forecast of
Chronos-Bolt, which predicts quantiles directly (levels from 0.1 to 0.9, no
sampling, so `num_samples` and `seed` are not used):

```python
bolt = FoundationModel.from_pretrained("amazon/chronos-bolt-tiny")
low, median, high = bolt.forecast_quantiles(past, prediction_length=12, quantile_levels=(0.1, 0.5, 0.9))
```

For Chronos-T5 it returns the quantiles of the sample paths of `forecast`.

The model reads only `past` (its last `context_length` values), so nothing
after it can leak into the forecast.

## Known limitations

- Missing values (NaN) are rejected by both backends (Candle's T5 takes no
  attention mask, and the two must behave alike). Impute first. In Rust the transfer wrappers skip such an instance and count
  it in `skipped()`.
- Chronos-Bolt: torch backend only, forecasts of at most 64 steps, and no
  sample paths (`forecast` raises; use `forecast_quantiles`). It has not been
  run on a GPU.
- With candle: a forecast is at most `prediction_length` steps (64 for
  Chronos-T5), one series per forward pass, CPU only, and about 2 times
  slower than torch on the machine we measured (see the
  [report](reports/2026-12-08-foundation.md)).
- Training is for a classification or regression head on windows. The
  forecaster is not trained, and multi-label targets are not supported.
- The whole learner cannot be pickled; `save_adapter` stores the trained
  weights, not the optimiser state or the replay buffer.
- CI runs the tests of both backends on Linux and CPU only. The release
  workflow, which builds the wheels, tests the Rust backend only.
- The embedding is the mean of the encoder output. Chronos divides a window
  by its mean absolute value, so the embedding describes the shape of the
  window and not its level.
- Candle 0.11 scales T5 logits by `sqrt(d_model)` where T5 divides by it.
  `chronos.rs` undoes this; the reference tests fail if Candle changes it.
- Multi-label classification, anomaly detection and delayed labels have no
  dedicated support. An anomaly detector can be run on `encoder.embed(X)`.

## Tests

- `cargo test --release -p fugaxml-foundation` and
  `pytest python/tests/test_foundation.py` use a 51 KB randomly initialised
  Chronos-format model (`tests/fixtures/tiny-chronos`) with reference values
  from PyTorch, so they need no download. `tests/fixtures/tiny-chronos-bolt`
  is the same for Chronos-Bolt (Python tests, torch backend).
- `pytest python/tests/test_foundation_continual.py` covers LoRA (gradient
  check, frozen pretrained weights), replay buffers, microbatch semantics,
  checkpoints and the drift policies. It needs `chronos-forecasting`, like
  the PyTorch half of `test_foundation.py`; without it they are skipped.
- `FUGAXML_NETWORK_TESTS=1` adds the tests of the real pretrained model.
- `tests/fixtures/make_reference.py` regenerates the reference values.

## Roadmap

Not implemented. In the order we would do it:

1. More forgetting mitigation: prioritised replay, Elastic Weight
   Consolidation, distillation. Only replay exists.
2. More drift actions: a new adapter per concept and switching between
   adapters, restoring a checkpoint. Drift signals from the embedding
   distribution or calibration.
3. Adapting the forecaster itself (self-supervised, on the series) instead of
   a classification or regression head.
4. More models (TimesFM, MOMENT, a text encoder).
5. AutoML over encoders, heads and adapter settings; adaptive-rank LoRA;
   plasticity management beyond the telemetry above.
