# Tabular foundation models as online in-context learners

Date: 2026-12-10. Scope: `OnlineInContextLearner` with TabICL and TabPFN on
three tabular streams, against a Hoeffding Tree and an Adaptive Random
Forest.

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

## Limits

- One run per configuration, three streams, 10,000 instances each.
- Default settings of both models; no tuning of the context size beyond the
  two values shown.
- TabPFN's current weights (2.5 and later) were not measured.
- Regression was tested for correctness with a nearest-neighbour regressor
  only, not measured with these models.
- CPU-only cost was not measured.
