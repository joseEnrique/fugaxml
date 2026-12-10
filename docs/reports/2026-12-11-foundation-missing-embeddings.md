# Missing values in embeddings: the model's mask against forward filling

Date: 2026-12-11. Scope: `model.embed(x, missing="mask")`, which lets the
model mask missing values and averages only the positions that hold
observed values, against `missing="ffill"`, for classifying series that
have gaps. Guide: [foundation-forecasting.md](../foundation-forecasting.md#series-of-different-lengths-and-gaps-in-embeddings).

Result: neither is better everywhere. With single values missing at random,
forward filling is ahead by 0.1 to 1.8 points on average, depending on the
model. With one long gap per series the mask is ahead: by 4.9 points on
average for Chronos-T5 (13.0 at most), 2.3 for Chronos-2, and under 1 for
Chronos-Bolt and Chronos-3.

## Setup

- 3,000 shuffled series of ECG5000 (140 values, 5 classes) and of
  ElectricDevices (96 values, 7 classes), UCR archive.
- From each series 10, 30 or 50 % of the values are removed (seed 0):
  single values at random, or one run of consecutive values at a random
  place.
- A frozen encoder; an Adaptive Random Forest of 10 trees learns on the
  embeddings, test-then-train. Accuracy over the 3,000 series. One run per
  cell.
- "ffill" replaces a missing value by the last observed one and cuts what
  precedes the first observed value. A variant that keeps the length by
  carrying the first observed value backwards was also run; it differs from
  "ffill" by 0.0 points on average (-2.3 to +1.3) and is in the raw output
  only.
- RTX 2070, torch 2.11.0+cu128, chronos-forecasting 3.0.0.
  `python docs/reports/foundation/bench_missing_embeddings.py cuda out.json`;
  raw output in `foundation/results_missing_embeddings.json`.

## Accuracy, mask / forward fill

ECG5000:

| | Chronos-T5 tiny | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny |
|---|---|---|---|---|
| Complete series | 90.6 | 90.8 | 88.9 | 91.8 |
| 10 % at random | 89.6 / 90.2 | 90.8 / 91.5 | 89.3 / 88.7 | 90.4 / 91.3 |
| 30 % at random | 89.0 / 88.5 | 89.5 / 90.7 | 89.0 / 88.7 | 91.1 / 91.8 |
| 50 % at random | 88.5 / 89.0 | 88.8 / 90.6 | 87.1 / 87.5 | 90.6 / 91.5 |
| 10 % in one run | 88.8 / 88.2 | 90.7 / 90.7 | 88.1 / 88.5 | 90.2 / 91.4 |
| 30 % in one run | 87.4 / 81.0 | 87.7 / 89.1 | 85.4 / 82.9 | 87.9 / 87.8 |
| 50 % in one run | 87.3 / 74.3 | 89.3 / 86.8 | 85.8 / 80.1 | 88.1 / 87.7 |

ElectricDevices:

| | Chronos-T5 tiny | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny |
|---|---|---|---|---|
| Complete series | 63.8 | 64.2 | 59.3 | 67.1 |
| 10 % at random | 59.9 / 61.2 | 60.5 / 62.8 | 56.9 / 58.8 | 63.4 / 66.7 |
| 30 % at random | 58.5 / 57.3 | 56.8 / 58.7 | 53.1 / 55.7 | 59.5 / 61.1 |
| 50 % at random | 54.0 / 53.8 | 51.0 / 53.7 | 47.2 / 48.8 | 52.4 / 54.9 |
| 10 % in one run | 61.1 / 62.1 | 59.9 / 59.8 | 57.8 / 57.4 | 64.2 / 62.6 |
| 30 % in one run | 59.4 / 55.7 | 54.9 / 53.7 | 54.0 / 51.1 | 59.3 / 55.1 |
| 50 % in one run | 58.7 / 51.9 | 49.7 / 49.2 | 51.0 / 48.2 | 53.0 / 53.8 |

Mask minus forward fill, mean of the six cells of each kind (lowest and
highest in brackets):

| | Chronos-T5 tiny | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny |
|---|---|---|---|---|
| At random | -0.1 [-1.3, 1.2] | -1.8 [-2.7, -0.7] | -1.0 [-2.6, 0.5] | -1.7 [-3.3, -0.7] |
| In one run | 4.9 [-0.9, 13.0] | 0.5 [-1.4, 2.5] | 2.3 [-0.4, 5.7] | 0.7 [-1.2, 4.2] |

## Reading

- A single missing value is well guessed by its neighbour, and the filled
  series is one the model has seen the like of. A masked value removes a
  position (Chronos-T5) or leaves a hole inside a patch (the patch models),
  which costs a little more than the guess.
- A long gap filled with one repeated value is a flat stretch that was
  never in the series; the embedding then describes it. Chronos-T5, which
  reads value by value, suffers most (74.3 % against 87.3 % with the mask
  on ECG5000 with half of each series missing).
- The patch models with a mask lose whole patches of a long gap, and with
  forward filling they see flat patches; for Chronos-Bolt and Chronos-3 the
  two cost about the same.
- So: `missing="mask"` when gaps are long (a sensor that is off for a
  while), `missing="ffill"` when single readings are lost. The default
  stays `"error"`: the choice depends on the data and should be made by
  the user.

## Limits

- Two datasets, short series (96 and 140 values), one run per cell: single
  cells differ by a point or two for no reason that can be read from them.
- A frozen encoder with a forest on top. With an adapted encoder
  (`OnlineAdapterLearner(..., missing="mask")`) only the mechanics were
  tested, not the accuracy.
- Gaps were placed at random. Gaps that depend on the class (a sensor that
  fails in one condition) would favour whichever method lets that be seen.
