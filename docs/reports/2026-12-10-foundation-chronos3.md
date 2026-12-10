# Chronos-3: unstable online adaptation after a drift

Date: 2026-12-10. Scope: `DriftAwareFoundationLearner` with LoRA on the three
Chronos-3 sizes, on a stream whose labels change abruptly. Earlier reports
had single runs of 67.6 % (tiny), 92.5 % (mini) and 67.9 % on CPU against
92.2 % on GPU (small) for the same configuration.

Result: reproduced on all three sizes, on both GPUs and on CPU. The cause is
the drift action that multiplied the learning rate of the LoRA adapters,
together with the head, right after a detection. The fix makes that boost
apply to the head only. Mean accuracy over three seeds goes from 70.3, 85.8
and 78.9 % to 89.6, 91.3 and 91.5 % (tiny, mini, small), the worst seed from
65.9 to 84.6 %, and Chronos-T5 is unchanged (92.7 to 92.6 %). Adding the
existing "reset_head" action reaches 97.1 to 97.6 % on all four models.

## Setup

- Stream: the abrupt stream of `foundation/bench.py`: 3,000 windows of 64
  values, three waveform classes, the labels renamed at instance 1,500.
- Learner: `DriftAwareFoundationLearner(schema, model, ADWIN(), "continuous",
  adapter=LoRA(rank=8, alpha=16))` with every other setting at its default
  (LoRA rate 1e-4, automatic head rate, actions `clear_replay` and
  `boost_learning_rate` with `boost=5`, gradient clipping at 1).
- Seeds 1, 2 and 3 (the stream, the adapters and the replay buffer change
  with the seed).
- chronos-forecasting 3.0.0, torch 2.11.0+cu128. RTX 4060 (`cuda:0`), RTX
  2070 (`cuda:1`), and the CPU of the same machine (i7-6700K, 4 threads).
- `python docs/reports/foundation/bench_chronos3.py DEVICE OUT.json [model ...]`.
  The script records loss, gradient norm, learning rates and embedding size
  at every step. Candidate fixes were tried there by patching the learner,
  before any was put in the library. Raw output:
  `foundation/results_chronos3.json` (per-step traces kept for Chronos-3
  tiny, seed 1).

## Reproduction

Accuracy over the 3,000 instances, mean of three seeds, with the lowest and
highest seed in brackets. Library as it was before the fix.

| | Chronos-3 tiny | Chronos-3 mini | Chronos-3 small | Chronos-T5 tiny |
|---|---|---|---|---|
| Defaults | 70.3 [67.2, 75.1] | 85.8 [74.2, 92.3] | 78.9 [65.9, 92.2] | 92.7 [92.0, 93.1] |
| Head only, no LoRA | 92.7 [91.8, 93.4] | 93.0 [92.6, 93.2] | 92.5 [92.2, 92.9] | 94.3 [93.5, 94.9] |
| No learning-rate boost | 81.5 [78.3, 85.8] | 88.6 [85.5, 90.7] | 90.1 [82.3, 94.4] | 83.8 [83.5, 84.1] |
| No drift actions at all | 77.2 | 80.6 | 80.4 | 77.6 |
| No gradient clipping | 78.9 [66.2, 85.6] | 79.4 [67.0, 90.9] | 65.5 [65.4, 65.7] | 94.6 [93.4, 95.1] |

Accuracy on the last 500 instances, long after the drift, with the
defaults: 61 % (tiny), 93 % (mini), 78 % (small), 100 % (Chronos-T5). So
Chronos-3 does not only recover slowly: in several runs it never recovers.
The problem is specific to Chronos-3 with LoRA: without adapters the same
models are stable (the three seeds within 1.6 points), and Chronos-T5 with
adapters is stable.

## Cause

The trace of Chronos-3 tiny, seed 1, around the drift (one step every 32
instances; the drift is at 1,500 and is detected at 1,536):

| Instance | With LoRA: loss | gradient norm | Head only: loss | gradient norm |
|---|---|---|---|---|
| 1,472 | 0.00 | 0.0 | 0.00 | 0.0 |
| 1,504 | 1.23 | 39 | 0.78 | 1.3 |
| 1,536 | 18.57 | 587 | 11.70 | 15.6 |
| 1,568 | 8.74 | 683 | 9.61 | 21.7 |
| 1,600 | 2.31 | 294 | 6.86 | 15.6 |
| 1,632 | 2.98 | 258 | 4.99 | 10.5 |

Three facts together:

1. Chronos-3 embeddings are large (their absolute values sum to about 420
   per window, against about 0.5 per component for Chronos-T5), so a head
   trained to zero loss gives very confident outputs. When the labels
   change, it is confidently wrong: the loss jumps to 12 to 19, where an
   untrained head would be at 1.1.
2. That loss is sent back into the adapters. Their gradient is about 40
   times the head's (587 against 15.6). Its direction is "change the
   representation so that the old head gives the new labels", which is not
   what is wanted: the representation was fine, the head is what is wrong.
3. At that very moment the `boost_learning_rate` action multiplied every
   learning rate by 5, the adapters' included, for 256 instances. The
   adapters moved five times faster along that direction while the head was
   relearning on top of them.

Without the boost Chronos-3 is better (70.3 to 81.5 % for tiny), and the
boost is what Chronos-T5 needs to recover quickly (83.8 % without it, 92.7 %
with it): what helps one family hurt the other, as long as the boost
applied to both groups of weights.

The earlier difference between CPU and GPU (67.9 against 92.2 % for small)
was not a difference between devices: the run-to-run spread of this
configuration covers both numbers (65.9 to 92.2 % across seeds on one GPU).
Once the adapters are being pushed far, small numerical differences decide
whether a run recovers.

## Candidate fixes

Each tried on the unchanged library by patching the learner in the script.
Mean accuracy, three seeds, lowest and highest in brackets.

| | Chronos-3 tiny | Chronos-3 mini | Chronos-3 small | Chronos-T5 tiny |
|---|---|---|---|---|
| Defaults (before) | 70.3 [67.2, 75.1] | 85.8 [74.2, 92.3] | 78.9 [65.9, 92.2] | 92.7 [92.0, 93.1] |
| **Boost the head only** | 89.6 [88.9, 90.7] | 91.3 [87.5, 93.5] | 91.6 [84.6, 95.7] | 92.6 [92.1, 93.0] |
| Freeze the adapters during the adaptation window | 90.7 [90.0, 91.4] | 90.0 [88.7, 92.3] | 90.6 [88.3, 92.4] | 92.7 [92.5, 93.0] |
| Clip the gradients of head and adapters separately | 80.2 [71.8, 92.4] | 88.4 [73.9, 95.8] | 76.6 [65.6, 88.6] | 94.6 [93.5, 95.1] |
| Adapter rate 1e-5 instead of 1e-4 | 87.2 [86.2, 88.5] | 90.9 [90.6, 91.1] | 91.2 [91.0, 91.3] | 92.1 [91.2, 92.7] |
| Add "reset_head" to the actions | 97.5 [97.4, 97.6] | 97.2 [96.4, 97.7] | 88.1 [74.2, 96.3] | 97.1 [96.9, 97.2] |

- Boosting the head only removes the cause, costs Chronos-T5 nothing and
  changes no default value. It was chosen.
- Freezing the adapters during the window is as good, but it is a new
  behaviour for every user of the action, and it stops the adapters from
  learning exactly when the data is new.
- Separate clipping does not help: the optimiser (AdamW) rescales the
  gradients anyway.
- A lower adapter rate helps but is a per-model setting, and leaves the
  mechanism in place.
- Resetting the head removes fact 1 (the confidently wrong head; the highest
  loss after the drift is 1.4 instead of 19) and is the best option for
  three models, but with the adapters still boosted it was unstable on
  Chronos-3 small (74.2 to 96.3 %).

## The fix and its verification

`DriftAwareFoundationLearner._set_boost` now multiplies the learning rate of
the head only; the adapters keep their rate. A regression test checks the
two rates through a drift (`test_drift_boost_raises_the_head_rate_only`); no
expected value of an existing test was changed.

With the fixed library, mean of three seeds:

| | Chronos-3 tiny | Chronos-3 mini | Chronos-3 small | Chronos-T5 tiny |
|---|---|---|---|---|
| Defaults, GPU | 89.6 [88.9, 90.7] | 91.3 [87.5, 93.5] | 91.5 [84.6, 95.5] | 92.6 [92.1, 93.0] |
| Defaults, CPU | 89.6 [88.9, 90.7] | not run | 90.5 [84.0, 94.5] | not run |
| With "reset_head", GPU | 97.6 [97.6, 97.7] | 97.6 [97.5, 97.8] | 97.2 [97.0, 97.4] | 97.1 [96.9, 97.2] |
| Last 500 instances, defaults, GPU | 100 | 100 | 100 | 100 |

- Every run now recovers fully: the last 500 instances are at 99.7 to 100 %
  for the four models (61 to 93 % before for Chronos-3).
- CPU and GPU agree: seed by seed, Chronos-3 tiny gives 89.3, 90.7 and
  88.9 % on both; Chronos-3 small gives 92.9, 84.0 and 94.5 % on CPU and
  95.5, 84.6 and 94.5 % on GPU.
- With the fix, "reset_head" is stable on every model, small included.

## What remains

- With the defaults, LoRA on this stream is still 1 to 3 points below the
  head alone for every model, Chronos-T5 included: after a change of labels
  the adapters have nothing useful to learn and add some instability. One
  seed of Chronos-3 mini and one of small are 5 to 8 points below the
  others (87.5 and 84.6 %).
- "reset_head" is not a default action. On this stream it is clearly the
  best, but a reset throws away a good head when a detection is a false
  alarm; the [research report](2026-12-10-foundation-research.md) measures
  that trade-off.
- One kind of stream (labels renamed). The gradual, recurring and
  incremental streams were not rerun for Chronos-3 here.
