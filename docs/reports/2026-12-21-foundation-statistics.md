# The level of the values: `statistics` in the foundation learners

Date: 2026-12-21. Scope: the option `statistics=k` of
`OnlineTransferLearner`, `OnlineAdapterLearner` and
`DriftAwareFoundationLearner`. Guide:
[foundation.md](../foundation.md#the-level-of-the-values-statistics).

Result: on the one dataset measured, the level of the values carries much
of the class and the models' scaling removes it. Giving it back raised a
frozen model by 4 to 9 points and an adapted one by 0.4 to 7. Simple
statistics of the window, without any model, were as good as a frozen
model with them; only the adapted models were above.

## Why

The time-series models scale every series before reading it, so two
windows of the same shape at different levels give the same embedding. The
[report on several variables](2026-12-11-foundation-variates.md#different-rates-at-the-source)
found that a heart rate added nothing to accelerometers, and left the
reason unchecked. This report checks it.

## What others do

- catch22 scales each series; its documentation says to turn on `catch24`,
  which adds the mean and the standard deviation, when the location and
  the spread may matter (https://github.com/DynamicsAndNeuralSystems/catch22).
- "Pre-trained Forecasting Models: Strong Zero-Shot Feature Extractors for
  Time Series Classification" (arXiv 2510.26777) uses frozen forecasting
  models (Chronos, Chronos-Bolt, TimesFM, Moirai, TiRex and others) as
  feature extractors, each variable on its own. It notes that instance
  normalization removes the absolute values and the scale, cuts each
  series into 8 patches, and concatenates the mean, the standard
  deviation, the minimum and the maximum of each patch with the embedding.
  Its table reports, with this and a second augmentation (differencing)
  together, average accuracies that rise by 0 to 4 points depending on the
  model.

`statistics=k` with a frozen model is that recipe. With an adapted model
we found no published precedent: the paper keeps the model frozen. There
the statistics, scaled by their running mean and deviation, go through a
network with one hidden layer of 32 whose outputs are added to the
head's. That design is ours and is measured below.

## Setup

- Data, windows and order as in "Different rates at the source": PAMAP2,
  windows of 2.56 seconds, six accelerometer variables of 256 values
  ("motion") and the 20 heart-rate readings before the end of the window;
  12 classes; 5,000 shuffled windows, seeds 1 and 2, test-then-train.
  Accuracy, mean of the two seeds.
- Frozen: `OnlineTransferLearner` with an adaptive random forest of 10
  trees. Adapted: `OnlineAdapterLearner` with LoRA rank 8; its row without
  statistics is from the earlier report, same configuration.
- Chronos-2 on an RTX 4060, the others on an RTX 2070; torch 2.11.0+cu128.

## Results

Motion only:

| | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny |
|---|---|---|---|
| Frozen | 72.8 | 72.4 | 78.7 |
| Frozen, `statistics=1` | 76.2 | 74.4 | 80.3 |
| Frozen, `statistics=8` | 82.0 | 78.4 | 83.1 |
| LoRA | 78.1 | 78.6 | 86.5 |
| LoRA, `statistics=1` | 84.7 | 84.6 | 87.1 |
| LoRA, `statistics=8` | 85.5 | 85.2 | 86.9 |

Motion and heart rate (the heart rate at its own rate, `variates=[256] * 6 + [20]`):

| | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny |
|---|---|---|---|
| LoRA | 78.2 | 78.5 | 86.3 |
| Frozen, `statistics=8` | 81.9 | 78.4 | 80.5 |
| LoRA, `statistics=8` | 86.1 | 86.0 | 87.2 |

Without any model, the same statistics as the only features (computed in
the experiment script, three classifiers of the library):

| | Naive Bayes | Hoeffding tree | Adaptive random forest |
|---|---|---|---|
| Mean and deviation of each motion variable (12 numbers) | 79.8 | 79.8 | 82.4 |
| The same with the heart rate (14 numbers) | 82.7 | 82.7 | 84.5 |
| Statistics in 8 patches of motion (192 numbers) | 82.4 | 82.4 | 81.8 |
| The same with the heart rate (224 numbers) | 83.2 | 83.2 | 81.1 |

## Reading

- The level carries the class here. A dozen numbers per window, without a
  model, reach 80 to 84.5 %, above every frozen model without statistics
  (72 to 79 %) and above two of the three adapted ones.
- Frozen models: `statistics=8` adds 9.2, 6.0 and 4.4 points;
  `statistics=1` adds 3.4, 2.0 and 1.6. Cutting the window in pieces
  matters. But a frozen model with statistics (78.4 to 83.1 %) is at
  most a point above the statistics alone (about 82 %): on this dataset
  the frozen embedding adds little or nothing to them.
- Adapted models: `statistics=8` adds 7.4 and 6.6 points to Chronos-Bolt
  and Chronos-2, and 0.4 to Chronos-3, which was already the best. Here
  both parts count: the result (85 to 87 %) is above the model alone and
  above the statistics alone. With `statistics=1` the gain is nearly the
  same (within 0.8 points).
- The heart rate, which added nothing as a scaled series, adds 0.3 to 0.8
  points through its statistics in the adapted models, and 2 to 3 points
  without a model when given as a mean and a deviation. With a frozen
  model and the forest it adds nothing, and with Chronos-3 the cell is 2.6
  points lower: 32 more columns of little use to the forest.
- A control with the small network alone (the head's outputs multiplied by
  zero, mean and deviation of the whole window, in
  `bench_levels_head.py`): 76.2 % with motion and 77.3 % with the heart
  rate. The same network next to an adapted model gave 84.5 to 87 %.
- Time per run: 7 to 18 % more for the frozen learners with
  `statistics=8` (1 to 4 % with 1); for the adapted ones 4 to 5 seconds
  more with `statistics=1` and 21 to 26 with 8, on runs of 30 to 91
  seconds.

## Limits

- One dataset, chosen because the earlier result pointed at it, two
  seeds, the smallest models, shuffled windows. The paper, over many
  datasets, reports smaller gains; expect less where the class is in the
  shape.
- The design for adapted models (a side network, its size, its rate of
  0.01) was not compared with alternatives, and has no published
  precedent that we found.
- `statistics` was not measured with joint encoding, with regression or
  with multi-label targets, though the code path is the same.

Scripts: `foundation/bench_statistics.py` (the learners of the library),
`foundation/bench_levels.py` (statistics next to frozen embeddings and
alone, computed in the script) and `foundation/bench_levels_head.py` (the
first version of the side network, patched onto the learner, and its
control). Raw output: `foundation/results_statistics.json`,
`results_levels.json`, `results_levels_head.json`.
