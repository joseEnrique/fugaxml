# Several variables per window in the classification learners

Date: 2026-12-11. Scope: `variates=n` and `joint=True` in
`FoundationModel.embed`, `OnlineTransferLearner`, `OnlineAdapterLearner`
and `DriftAwareFoundationLearner`. An instance holds `n` variables one
after another; each goes through the encoder and the learner reads their
embeddings side by side. With `joint=True` (Chronos-2 and Chronos-3) the
variables attend to each other inside the encoder. Guide:
[foundation.md](../foundation.md#several-variables-per-window).

Result: more variables helped on all three datasets and for every model.
On PTB-XL with LoRA, macro-F1 went from 37 to 42 with one ECG lead to 41 to
53 with the twelve. On two UEA datasets accuracy rose by 14 to 23 points
from the first variable to all of them. Encoding the variables jointly
added 0.1 to 1.8 points over encoding each on its own in 13 comparisons of
15, and lost 0.1 and 1.2 in the other two; it is not the main effect.

## Setup

- PTB-XL: the 3,000 records of the [multi-label report](2026-12-11-multilabel.md),
  five diagnostic groups as a 0/1 vector, with lead II alone, leads I, II
  and V2, and all twelve (1,000 values each). Macro-F1.
- UEA archive: LSST (4,925 series, 6 variables of 36 values, 14 classes)
  and WalkingSittingStanding (10,299 series, 3 variables of 206 values, 6
  classes; 5,000 shuffled series used). Accuracy.
- `OnlineAdapterLearner`, linear head or LoRA rank 8, default rates,
  test-then-train, seeds 1 and 2 (means).
- Chronos-2 small with twelve leads did not fit in 8 GB with the default
  steps (32 new and 32 replayed instances, 768 series of 1,000 values per
  step), so its four twelve-lead cells use `update_every=8`. They are
  comparable with each other, and not strictly with the cells of one and
  three leads of the same model. Chronos-3 tiny with twelve leads encoded
  jointly and LoRA did not fit either; that cell is left empty instead of
  changing its settings.
- Chronos-2 on an RTX 4060, the others on an RTX 2070; torch 2.11.0+cu128.
  `python docs/reports/foundation/bench_variates.py DEVICE PTBXL_CACHE OUT.json [model ...]`;
  raw output in `foundation/results_variates.json`.

## PTB-XL, macro-F1

| Model | Learner | Lead II | 3 leads, each on its own | 3 leads, jointly | 12 leads, each on its own | 12 leads, jointly |
|---|---|---|---|---|---|---|
| Chronos-Bolt tiny | linear head | 35.5 | 35.6 | not available | 38.4 | not available |
| Chronos-Bolt tiny | LoRA rank 8 | 36.7 | 37.6 | not available | 40.7 | not available |
| Chronos-2 small | linear head | 31.9 | 31.9 | 33.7 | 43.0 | 44.0 |
| Chronos-2 small | LoRA rank 8 | 37.3 | 41.2 | 41.3 | 51.2 | 52.7 |
| Chronos-3 tiny | linear head | 35.3 | 37.2 | 37.8 | 39.2 | 38.0 |
| Chronos-3 tiny | LoRA rank 8 | 42.2 | 45.6 | 45.5 | 48.6 | did not fit |

Seconds for the stream with LoRA: Chronos-Bolt 17, 19 and 32 for one,
three and twelve leads; Chronos-3 41, 51 and 96; Chronos-2 48, 69 and 181.

## LSST, accuracy

| Model | Learner | First variable | 6 variables, each on its own | 6 variables, jointly |
|---|---|---|---|---|
| Chronos-Bolt tiny | linear head | 33.5 | 55.9 | not available |
| Chronos-Bolt tiny | LoRA rank 8 | 34.2 | 56.6 | not available |
| Chronos-2 small | linear head | 33.9 | 56.4 | 56.6 |
| Chronos-2 small | LoRA rank 8 | 35.3 | 58.0 | 58.4 |
| Chronos-3 tiny | linear head | 37.7 | 60.2 | 60.3 |
| Chronos-3 tiny | LoRA rank 8 | 39.9 | 62.1 | 63.3 |

## WalkingSittingStanding, accuracy

| Model | Learner | First variable | 3 variables, each on its own | 3 variables, jointly |
|---|---|---|---|---|
| Chronos-Bolt tiny | linear head | 65.8 | 84.5 | not available |
| Chronos-Bolt tiny | LoRA rank 8 | 66.6 | 86.0 | not available |
| Chronos-2 small | linear head | 64.0 | 84.8 | 86.0 |
| Chronos-2 small | LoRA rank 8 | 68.7 | 86.6 | 88.2 |
| Chronos-3 tiny | linear head | 72.2 | 86.4 | 87.5 |
| Chronos-3 tiny | LoRA rank 8 | 74.8 | 88.4 | 90.0 |

## Reading

- The gain comes from reading the other variables at all, and a model
  without joint encoding (Chronos-Bolt) gets it too.
- Joint encoding is a small, fairly consistent addition on these datasets:
  +1.1 to +1.6 on WalkingSittingStanding, +0.1 to +1.2 on LSST, +0.1 to
  +1.8 on PTB-XL in five cells of seven, -0.1 and -1.2 in the other two.
  With two seeds, differences under about a point are within the spread.
  It matters more when the class is in how the variables relate: in the
  guide's example, where the class is whether two sensors move together,
  encoding each on its own gives 61 % and encoding jointly 99 %.
- Memory and time grow with the number of variables: each is a series
  through the encoder, in prediction and in every training step.

## Limits

- Three datasets, two seeds, the smallest models; nothing tuned.
- Variables must have the same length and the same sampling.
- With LoRA and joint encoding, the adapters still go only into the layers
  that read one series; the layers that mix the variables stay frozen.
- The step size of Chronos-2 on twelve leads differs from its other cells,
  as said above.
