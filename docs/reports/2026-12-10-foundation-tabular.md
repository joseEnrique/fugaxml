# Tabular foundation models as online in-context learners

Date: 2026-12-10. Scope: `OnlineInContextLearner` with TabICL and TabPFN on
three tabular streams, against a Hoeffding Tree and an Adaptive Random
Forest, and, [for regression](#regression), on two more against FIMT-DD and
an Adaptive Random Forest regressor.

Result: with a context of the newest 1,000 labelled instances, TabICL and
TabPFN v2 are more accurate than an Adaptive Random Forest on two streams of
three (by 2 to 3 points) and less on Electricity (by 4 to 5), and take
several hundred times longer. Keeping the newest instances is the context
that works; a reservoir is worse on every stream.

## Setup

- tabicl 2.2.1 (checkpoint `tabicl-classifier-v2-20260212`) and tabpfn 10.3.0
  with the version 2 weights, default settings, RTX 4060, torch 2.11.
  TabPFN's newer weights need a licence acceptance and were not used.
- 10,000 instances per stream: the first 10,000 rows of Electricity (8
  attributes, 2 classes) and of Covertype (54 attributes, 7 classes), and
  rows 45,000 to 55,000 of the SEA stream of `benchmarks/` (3 attributes, 2
  classes, 10 % label noise), which has an abrupt drift in the middle.
- Test-then-train in blocks of 32 for the in-context learners: a block is
  predicted with the context as it was before the block, then its labels
  are stored (`refit_every=32`). The two baselines predict and learn
  instance by instance, which favours them slightly.
- One run per configuration. `python docs/reports/foundation/bench_tabular.py`,
  raw output in `foundation/results_tabular.json`.

## Accuracy

Percent of the 10,000 instances predicted correctly.

| | Electricity | Covertype | SEA with a drift |
|---|---|---|---|
| Hoeffding Tree | 85.6 | 60.2 | 85.3 |
| Adaptive Random Forest, 10 trees | 91.3 | 80.2 | 86.8 |
| TabICL, newest 1,000 | 86.3 | 83.4 | 88.9 |
| TabICL, newest 250 | 85.8 | 84.5 | 87.4 |
| TabICL, reservoir of 1,000 | 84.6 | 76.4 | 86.7 |
| TabICL, newest 1,000 + ADWIN | 86.5 | 83.7 | 88.9 |
| TabICL, reservoir of 1,000 + ADWIN | 86.2 | 80.1 | 86.7 |
| TabPFN v2, newest 1,000 | 87.0 | 83.4 | 88.8 |

- On Covertype and SEA every in-context learner with the newest instances
  is above the Adaptive Random Forest. On Electricity none is: the forest
  has 91.3 % and the best in-context learner 87.0 %.
- A context of 250 is as good as one of 1,000 on Electricity and Covertype
  and 1.5 points worse on SEA.
- A reservoir, which keeps a uniform sample of everything seen, is worse
  than the newest instances on the three streams, by 2 to 7 points: these
  streams change, and old rows stay in it.
- TabICL and TabPFN v2 are within a point of each other.

## Drift detection

Detections by ADWIN on the prediction errors; a detection empties the
context except for the newest 64 instances.

| | Electricity | Covertype | SEA with a drift |
|---|---|---|---|
| TabICL, newest 1,000 + ADWIN | 8 | 3 | 0 |
| TabICL, reservoir of 1,000 + ADWIN | 9 | 2 | 0 |

With the newest instances as context the detector changes accuracy by 0.3
points at most. With a reservoir it recovers part of what the reservoir
loses (76.4 % to 80.1 % on Covertype, 84.6 % to 86.2 % on Electricity). On
SEA the drift was never detected, with 10 % label noise and a small change
in the error rate, so those rows equal the ones without a detector.

## Time

Seconds for the 10,000 instances, everything included.

| | Electricity | Covertype | SEA with a drift |
|---|---|---|---|
| Hoeffding Tree | 0.0 | 0.1 | 0.0 |
| Adaptive Random Forest, 10 trees | 0.1 | 0.5 | 0.1 |
| TabICL, newest 1,000 | 205.3 | 379.7 | 202.3 |
| TabICL, newest 250 | 143.3 | 238.0 | 149.2 |
| TabICL, reservoir of 1,000 | 202.0 | 416.4 | 202.2 |
| TabICL, newest 1,000 + ADWIN | 180.7 | 367.0 | 202.3 |
| TabICL, reservoir of 1,000 + ADWIN | 176.7 | 379.3 | 201.8 |
| TabPFN v2, newest 1,000 | 86.4 | 217.2 | 78.7 |

For TabICL on Electricity, 122 s are the 312 fits and 81 s the
predictions; for TabPFN v2, 29 s and 57 s. The baselines run on the CPU.
Predicting one instance per call instead of blocks of 32 took about 0.3 s
per instance with TabICL (measured separately on 200 rows), which would be
about 50 minutes for a stream of this size.

## Regression

`TabICLRegressor` and `TabPFNRegressor` (version 2 weights) through the same
learner, against FIMT-DD and an Adaptive Random Forest regressor of 10
trees. Two streams of 8,000 instances: the first 8,000 rows of California
housing (8 attributes, no known drift) and Friedman's function 1 with noise
of deviation 1, whose inputs swap roles at row 4,000 (10 attributes, an
abrupt drift, seed 0). Every learner, the baselines included, goes through
`prequential_evaluation(..., batch_size=32)`: a block of 32 is predicted
before any of its targets is learned. The detector is ADWIN on the absolute
error divided by the deviation of the targets seen before. One run each.
`python docs/reports/foundation/bench_tabular_regression.py`, raw output in
`foundation/results_tabular_regression.json`.

Mean absolute error (R2 in brackets); lower MAE is better.

| | California housing | Friedman with a drift | 500 instances after the drift |
|---|---|---|---|
| FIMT-DD | 0.558 (-0.85) | 2.967 (0.28) | 2.97 |
| Adaptive Random Forest, 10 trees | 0.392 (0.74) | 2.124 (0.68) | 3.10 |
| TabICL, newest 1,000 | 0.300 (0.81) | 1.096 (0.87) | 3.03 |
| TabICL, newest 1,000 + ADWIN | 0.317 (0.79) | 0.971 (0.90) | 1.48 |
| TabICL, reservoir of 1,000 | 0.310 (0.80) | 1.882 (0.66) | 3.69 |
| TabICL, reservoir of 1,000 + ADWIN | 0.317 (0.79) | 0.972 (0.90) | 1.49 |
| TabPFN v2, newest 1,000 | 0.317 (0.76) | 1.076 (0.87) | 3.06 |
| TabPFN v2, reservoir of 1,000 + ADWIN | 0.337 (0.71) | 0.942 (0.90) | 1.39 |

- With the newest 1,000 instances as context, both models are ahead of the
  two online regressors on both streams: MAE 19 to 23 % lower than the
  forest on California housing and 48 to 49 % lower on Friedman, for 120 to
  390 seconds on the GPU against under a second.
- On the stream with a drift the detector fires at 4,034 and 4,066, the
  first blocks after the change, and halves the error of the 500 instances
  that follow (3.03 to 1.48 for TabICL). It also repairs the reservoir,
  which without it keeps old rows for ever (1.882 to 0.972).
- On California housing, where no drift is known, ADWIN fires 18 times
  with TabICL and the error rises by 2 to 6 %: each detection empties a
  context that was still useful. The detector is worth its cost only when the
  relation between inputs and target really changes.

## Limits

- One run per configuration, three streams, 10,000 instances each (two
  streams of 8,000 for regression).
- Default settings of both models; no tuning of the context size beyond the
  two values shown.
- TabPFN's current weights (2.5 and later) were not measured.
- CPU-only cost was not measured.
