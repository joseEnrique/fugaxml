# Metrics of probabilities, multi-label selection and partial labels, adaptive intervals

Date: 2026-12-22. Scope: `ProbabilisticEvaluator` and
`ProbabilisticWindowedEvaluator`; `metric=` in `FoundationAutoML` for
multi-label schemas; unknown labels (-1) in the multi-label evaluators,
`BinaryRelevance`, `OnlineThresholds` and `DelayedLabels`; and
`AdaptiveInterval` for regressors. Guide:
[Probabilities, failure types with their own delay, and intervals](../examples/probabilities-and-intervals.md).

Machine: 16 virtual cores, 7 GB, no GPU. Script:
`docs/reports/metrics/bench_metrics.py` (seeds fixed in it). scikit-learn
1.9.1; CapyMOA 0.15.1.

## Summary

- The areas agree with scikit-learn exactly when the probabilities lie on
  the grid and within 0.001 otherwise; an update costs 0.8 microseconds.
- On a stream with 5 % positives the AUC of the classes predicted was
  0.65 where the AUC of the probabilities was 0.92: they are different
  quantities and the first one hides a model that ranks well.
- After a change, 90 % intervals with a fixed quantile covered 82 to 86 %
  of the next 1,000 targets; with the adaptation, 90 to 91 %, at the cost
  of intervals about 15 % wider there.
- On the multi-label stream tried, the three selection metrics chose the
  same candidate, and learning each label when it is confirmed gave half a
  point of macro-F1 over waiting for the slowest. Both are small or null
  results and are reported as such.

## The evaluator

1,000,000 pairs, 5 % positive.

| Evaluator | Per update | Reading the metrics |
|---|---|---|
| Cumulative, 1,000 bins | 0.80 microseconds | 0.008 ms |
| Window of 1,000 | 0.78 microseconds | 0.055 ms |
| Window of 100,000 | 0.76 microseconds | 8.2 ms |

The cumulative evaluator keeps 2,000 counters whatever the length of the
stream. Against scikit-learn on the same 1,000,000 pairs: `roc_auc`
0.92144 with a difference of 0.00002; `pr_auc` 0.53630 with a difference
of 0.0009. The tests check exact equality (to 1e-12) for probabilities on
the grid, and for the windowed evaluator on any probabilities.

## AUC of probabilities and of classes, cumulative and windowed

A `HoeffdingTree` on 100,000 instances, 6 features, 5 % positives; the
features that decide the class change at instance 50,000. Windows of
5,000.

| After | AUC of probabilities, cumulative | same, window | AUC of classes, cumulative | PR-AUC, cumulative | PR-AUC, window | Brier, window | ECE, window | Accuracy, cumulative |
|---|---|---|---|---|---|---|---|---|
| 45,000 | 0.919 | 0.930 | 0.653 | 0.504 | 0.549 | 0.030 | 0.006 | 95.9 % |
| 50,000 | 0.917 | 0.901 | 0.654 | 0.501 | 0.472 | 0.034 | 0.013 | 95.9 % |
| 55,000 | 0.894 | 0.673 | 0.642 | 0.443 | 0.098 | 0.061 | 0.061 | 95.6 % |
| 60,000 | 0.886 | 0.790 | 0.633 | 0.416 | 0.176 | 0.053 | 0.040 | 95.5 % |
| 100,000 | 0.867 | 0.846 | 0.611 | 0.359 | 0.382 | 0.040 | 0.014 | 95.2 % |

The change is plain in the window (PR-AUC from 0.55 to 0.10) and hardly
visible in the cumulative figures or in accuracy, which moves by 0.3
points.

## Intervals: coverage and width by horizon, before and after a change

Friedman's function, 20,000 instances, 10 features; at 10,000 the inputs
swap roles and the noise goes from a standard deviation of 1 to 3. Target
coverage 90 %, window of 500 errors. The horizon is how many events later
the label arrives (through `DelayedLabels`): the interval judged is the
one given at prediction time. Each cell: coverage, mean width.

`FIMTDD`:

| Adaptation | Labels | 2,000 to 10,000 | First 1,000 after | 11,000 to 20,000 |
|---|---|---|---|---|
| none (`gamma=0`) | at once | 0.902, 8.35 | 0.861, 13.42 | 0.901, 12.32 |
| none | 10 later | 0.904, 8.35 | 0.854, 13.39 | 0.902, 12.32 |
| none | 100 later | 0.903, 8.38 | 0.833, 13.24 | 0.901, 12.36 |
| `gamma=0.005` | at once | 0.899, 8.27 | 0.905, 15.21 | 0.899, 12.25 |
| `gamma=0.005` | 10 later | 0.900, 8.31 | 0.904, 15.17 | 0.899, 12.22 |
| `gamma=0.005` | 100 later | 0.899, 8.41 | 0.910, 15.69 | 0.899, 12.37 |

`AdaptiveRandomForestRegressor`, 10 trees:

| Adaptation | Labels | 2,000 to 10,000 | First 1,000 after | 11,000 to 20,000 |
|---|---|---|---|---|
| none | at once | 0.903, 7.13 | 0.851, 13.62 | 0.900, 12.48 |
| none | 10 later | 0.903, 7.12 | 0.846, 13.41 | 0.901, 12.47 |
| none | 100 later | 0.901, 7.12 | 0.816, 13.46 | 0.902, 12.52 |
| `gamma=0.005` | at once | 0.900, 7.08 | 0.901, 15.37 | 0.900, 12.44 |
| `gamma=0.005` | 10 later | 0.900, 7.08 | 0.900, 16.05 | 0.900, 12.41 |
| `gamma=0.005` | 100 later | 0.900, 7.15 | 0.906, 15.56 | 0.899, 12.54 |

Without adaptation the shortfall after the change grows with the horizon
(0.861, 0.854, 0.833 for `FIMTDD`), because the errors of the new regime
reach the window later. With it, coverage holds at every horizon. The
whole run of 20,000 instances took 0.2 to 0.5 s.

For reference, CapyMOA's two interval methods on the same data, labels at
once, around its own `FIMTDD`. They are other methods (not the one
implemented here) around another implementation of the regressor, so the
rows show what the alternatives give, not a like-for-like check:

| Method | 2,000 to 10,000 | First 1,000 after | 11,000 to 20,000 |
|---|---|---|---|
| CapyMOA `MVE` | 0.981, 13.04 | 0.799, 11.27 | 0.884, 11.71 |
| CapyMOA `AdaPI` | 0.951, 10.29 | 0.736, 9.94 | 0.872, 11.32 |
| `AdaptiveInterval(FIMTDD)`, `gamma=0.005` | 0.899, 8.27 | 0.905, 15.21 | 0.899, 12.25 |

What is whose: the adaptation rule is adaptive conformal inference (Gibbs
and Candes, 2021). Taking the quantile from a sliding window of the
regressor's prequential errors, and judging late-labelled intervals as
they were given, is how it was put together here.

## Multi-label: selection metric and partial labels

30,000 instances, 6 features, three failure types present in 19.4 %, 5.1 %
and 1.2 % of the instances. Base: `BinaryRelevance` of `HoeffdingTree`
(`grace_period=50`).

Selection between thresholds at 0.5 and thresholds learned online
(`grace_period=5000`, `warm_start=2000`), and the chosen model from
instance 7,000 on:

| `metric` | Score at 0.5 | Score learned | Chosen | Macro-F1 after | Hamming loss after |
|---|---|---|---|---|---|
| `"hamming"` | -0.0412 | -0.0411 | learned thresholds | 75.9 | 3.55 % |
| `"macro_f1"` | 0.581 | 0.657 | learned thresholds | 75.9 | 3.55 % |
| cost: a miss is 20 false alarms | -1.879 | -1.419 | learned thresholds | 75.9 | 3.55 % |

The three chose the same model, so on this stream the metric changed
nothing. What it shows is the margin: by Hamming loss the two candidates
are 0.0001 apart, a coin toss; by macro-F1 or by cost they are clearly
apart. The guide's smaller example and the tests have cases where the
choices differ.

Each failure type confirmed after its own delay (20, 500 and 5,000
events) against all three labels given together after 5,000, measured on
the predictions from instance 10,000 on:

| Labels | Macro-F1 | F1 per label | Time |
|---|---|---|---|
| each when known | 75.2 | 82.6, 73.5, 69.6 | 3.95 s |
| all after 5,000 | 74.8 | 82.2, 72.5, 69.6 | 1.30 s |

The stream does not change, so learning two labels earlier gains little:
0.4 and 1.0 points on those two labels. Three deliveries per observation
instead of one, each through the Python loop over the labels, cost three
times the time.

## Limits

- The probability metrics are binary. With more classes they describe one
  class against the rest.
- One stream per experiment and one seed: the figures show the behaviour,
  not a ranking.
- Partial labels were measured on a stationary stream; the case they are
  for, a change that the fast label reveals first, was not measured.
- Active learning with a budget, semi-supervised evaluation and
  incremental feature importance, which the roadmap lists for later in
  this phase, are not implemented.
