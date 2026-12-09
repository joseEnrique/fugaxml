# Foundation models on GPU: validation

Date: 2026-12-09. Scope: the PyTorch backend of `fugaxml.foundation` with
`device="cuda"`, which until now had only been run on CPU.

Result: every check passes on both cards. Embeddings, accuracy and
checkpoints on GPU equal those on CPU; no change to the library was needed.

## Setup

| | |
|---|---|
| Machine | Intel Core i7-6700K (8 threads), 22 GB RAM, Ubuntu 24.10 |
| GPUs | NVIDIA GeForce RTX 4060 (`cuda`, 8 GB) and RTX 2070 (`cuda:1`, 8 GB) |
| Driver | 570.133.20 (supports CUDA 12.8) |
| Software | fugaxml 0.2.0 from PyPI (the published wheel), torch 2.11.0+cu128, transformers 5.27.0, chronos-forecasting 3.0.0, Python 3.12.7 |
| Model | `amazon/chronos-t5-tiny`, pinned revision |

The default `pip install torch` brought a CUDA 13.2 build, which this driver
rejects ("driver too old"). Installing from
`https://download.pytorch.org/whl/cu128` fixed it. This is a property of the
driver, not of FugaxML.

Reproduce with:

    python docs/reports/foundation/validate_gpu.py [device] [--quick]

Raw output: `foundation/results_gpu.json` (RTX 4060, full run) and
`foundation/results_gpu_2070.json` (RTX 2070, without the accuracy
benchmark). One run per card, seed 1. The existing test files
(`test_foundation.py`, `test_foundation_continual.py`, with network tests on)
also pass on this machine: 32 passed; they run on CPU.

## Checks

| | Check | RTX 4060 | RTX 2070 |
|---|---|---|---|
| A | Loads on the device, every parameter on it; Candle refuses a GPU device | pass | pass |
| B | Embeddings equal the CPU ones | pass | pass |
| C | Forecast: shape, finite, repeatable with the same seed, rising for a ramp | pass | pass |
| D | NaN, infinite and empty input raise the same `ValueError` | pass | pass |
| E | `OnlineTransferLearner` with Naive Bayes, save and load | pass | pass |
| F | `OnlineAdapterLearner` with LoRA and replay | pass | pass |
| G | `DriftAwareFoundationLearner`, four policies | pass | pass |
| H | Pickle of a model on the GPU | pass | pass |
| I | Latency measured | done | done |
| J | Accuracy on the four drifting streams, GPU and CPU | pass | not run |

Details of what each check found:

- **B.** Largest absolute difference against CPU over 260 windows of length
  8, 64, 512 and 600: 2.5e-7 (RTX 4060) and 5.6e-8 (RTX 2070). Embedding
  values average 0.02 to 0.03 in magnitude, so this is float32 rounding.
  A row embedded alone and inside a batch differs by at most 4.5e-8.
- **C.** The same seed repeats exactly on one device, but GPU and CPU draw
  different samples: medians of 20 paths differ by up to 0.73 on a series
  around 100. Seeded forecasts are reproducible per device, not across
  devices.
- **E.** 99.2 % on the first 1,000 windows of the abrupt stream on both
  devices. A saved learner reloads onto the GPU and predicts the same.
- **F.** Trainable parameters 33,539 (LoRA 32,768 and head 771), all on the
  GPU; no pretrained weight changed after 5,000 instances; loss from 1.0986
  to 0.0005; peak GPU memory 306.7 MiB at every 1,000-instance mark, so it
  does not grow. A checkpoint saved on GPU and loaded into a CPU learner (and
  back) changes probabilities by at most 4.8e-7. `flush()` with 10 pending
  instances runs one step.
- **G.** Every policy recorded the drift (first detection at instance 1,536,
  the change is at 1,500). Accuracy on the abrupt stream: continuous 93.6,
  periodic 60.6, drift-triggered 80.2, hybrid 82.0. The CPU report has 80.2
  and 82.0 for the last two; periodic was not in it.

## Accuracy (check J)

Prequential accuracy in percent, 3,000 windows per stream, seed 1. "Report"
is `2026-12-09-foundation-adaptation.md` (another machine, torch 2.15, CPU).

| Strategy | Device | Abrupt | Gradual | Recurring | Incremental |
|---|---|---|---|---|---|
| Linear head | report | 87.5 | 90.9 | 72.4 | 86.4 |
| | CPU | 87.5 | 90.9 | 72.4 | 86.3 |
| | GPU | 87.5 | 90.9 | 72.4 | 86.3 |
| LoRA | report | 87.6 | 92.8 | 73.8 | 87.9 |
| | CPU | 87.6 | 92.8 | 73.8 | 87.9 |
| | GPU | 87.6 | 92.8 | 73.8 | 87.9 |
| LoRA + replay | report | 80.3 | 82.5 | 78.2 | 81.7 |
| | CPU | 80.3 | 82.4 | 78.2 | 81.6 |
| | GPU | 80.2 | 82.5 | 78.3 | 81.6 |
| Drift-aware, continuous | report | 93.5 | 93.8 | 87.5 | 96.6 |
| | CPU | 93.6 | 93.8 | 87.6 | 96.5 |
| | GPU | 93.6 | 93.8 | 87.6 | 96.5 |

The largest gap between any two rows of a strategy is 0.1 points, and the
drift detector fired the same number of times on GPU and CPU (2, 4, 4, 4).

## Speed

Milliseconds, RTX 4060 against the same machine's CPU with 4 threads.

| | CPU | GPU | Ratio |
|---|---|---|---|
| Embed, one window per call | 4.44 | 3.25 | 1.4 |
| Embed, batch of 64, per window | 2.48 | 0.128 | 19 |
| Embed, batch of 512, per window | 2.48 | 0.126 | 20 |
| Predict one instance (LoRA learner) | 5.1 | 3.9 | 1.3 |
| Update per instance, linear head | 1.98 | 0.15 | 13 |
| Update per instance, LoRA | 5.6 | 0.37 | 15 |
| Update per instance, LoRA + replay | 11.6 | 0.56 | 21 |

The RTX 2070 gives 3.30, 0.151 and 0.134 ms for the three embedding rows.

The GPU pays off for training steps and for batched embedding. For one
window at a time, which is what `predict` does in a stream, the gain is
small: with a model of 8 million parameters the per-call overhead dominates.
A full test-then-train pass with LoRA and replay costs about 4.5 ms per
instance on GPU against 16.7 ms on CPU, and 3.9 of those 4.5 ms are the
prediction.

## The other models on GPU

Added after the checks above, with the build of commit 08edf45 plus the
float32 fix below, on the RTX 4060: the eleven supported models through
`DEVICE=cuda python docs/reports/foundation/bench_models.py` (raw output in
`foundation/results_models_cuda.json`; the CPU columns are
`results_models.json`, measured on another machine, a virtual CPU without
AVX, so the time ratio mixes two machines). Columns: largest difference of an
embedding from the CPU's; largest difference in accuracy of the frozen
encoder with an Adaptive Random Forest over the four streams, in points;
accuracy of drift-aware LoRA on the abrupt stream; milliseconds per window of
batched embedding and of training.

| Model | Embedding, GPU against CPU | Frozen + ARF, gap | Adapted, CPU | Adapted, GPU | Embed, CPU | Embed, GPU | Step, CPU | Step, GPU |
|---|---|---|---|---|---|---|---|---|
| `amazon/chronos-t5-tiny` | 1.6e-07 | 0.0 | 92.0 | 92.0 | 4.46 | 0.10 | 18.7 | 0.62 |
| `amazon/chronos-t5-mini` | 1.0e-07 | 0.0 | 92.4 | 92.4 | 9.99 | 0.20 | 42.0 | 1.02 |
| `amazon/chronos-t5-small` | 6.9e-08 | 0.0 | 93.8 | 93.8 | 22.94 | 0.43 | 95.7 | 2.06 |
| `amazon/chronos-bolt-tiny` | 4.8e-07 | 0.4 | 80.1 | 80.1 | 0.36 | 0.06 | 1.6 | 0.37 |
| `amazon/chronos-bolt-mini` | 3.9e-07 | 0.1 | 84.3 | 84.3 | 0.79 | 0.06 | 3.4 | 0.36 |
| `amazon/chronos-bolt-small` | 4.2e-07 | 0.2 | 87.3 | 87.3 | 1.98 | 0.08 | 7.7 | 0.51 |
| `autogluon/chronos-2-small` | 6.9e-06 | 0.0 | 94.4 | 94.4 | 3.28 | 0.16 | 13.6 | 0.83 |
| `amazon/chronos-2` | 1.3e-06 | 0.0 | 95.1 | 95.1 | 13.33 | 0.30 | 57.2 | 1.61 |
| `amazon/chronos-3-tiny` | 2.4e-05 | 0.1 | 67.6 | 67.2 | 1.97 | 0.18 | 7.4 | 0.77 |
| `amazon/chronos-3-mini` | 3.1e-05 | 0.0 | 92.5 | 92.4 | 4.22 | 0.22 | 16.7 | 0.97 |
| `amazon/chronos-3-small` | 1.5e-05 | 0.3 | 67.9 | 92.2 | 17.22 | 0.41 | 69.7 | 1.83 |

- One defect found and fixed: on CUDA the official package loads Chronos-3 in
  float16, and the head and the LoRA adapters, which are float32, could not
  be applied to it (`RuntimeError: expected mat1 and mat2 to have the same
  dtype`). Every model is now loaded in float32 on every device.
- Embeddings agree with the CPU to rounding for every model, and the frozen
  encoder gives the same accuracy within 0.4 points.
- Adaptation gives the same accuracy on both devices, within 0.4 points, for
  ten models. For
  `amazon/chronos-3-small` it gives 92.2 % on GPU and 67.9 % on CPU: its
  adaptation after a drift is unstable (see `docs/foundation.md`), so
  rounding differences are enough to change the outcome.

## Not checked

- Half precision or `torch.autocast`.
- `device="mps"` (Apple) and non-NVIDIA GPUs.
- More than one seed, and the accuracy benchmark on the RTX 2070.
- Regression targets on GPU (the checks are classification).
