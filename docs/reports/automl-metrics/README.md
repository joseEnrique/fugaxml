# Selection metrics in the AutoML (2026-11-30)

`SuccessiveHalvingClassifier(evaluation_metric=...)` and
`BanditClassifier(metric=...)` now accept `"accuracy"` (default),
`"kappa"`, `"kappa_t"`, `"kappa_m"`, `"f1_score"` (macro F1 over all
classes), `"precision"` and `"recall"` (macro). The metric decides the
SuccessiveHalving ranking, the bandit's reward and which model is the best.
With `"accuracy"` the result is identical to before (exact comparisons with
integers; a test checks it).

## CapyMOA 0.15.1 does not support it

Checked on this machine on Electricity (2,000 instances, candidates
HoeffdingTree and NaiveBayes):

| | `"accuracy"` | `"kappa"` | `"f1_score"` |
|---|---|---|---|
| `BanditClassifier` | works (89.2 %) | `TypeError: 'NoneType' object is not callable` | same error |
| `SuccessiveHalvingClassifier` | 88.9 % | 88.9 % (ignores the parameter) | 88.9 % (ignores it) |

## Is selecting by another metric useful?

75 Hoeffding Tree configurations (the grid from the CapyMOA notebook),
20,000 instances. SuccessiveHalving with budget 40,000 (deterministic, 1
run); Bandit with ε = 0.1 and burn-in 150 (mean of 5 seeds). Result of the
full prequential evaluation, in %. Data: `results.csv`; script:
`compare_metrics.py`.

| Dataset | Method | Selection by | Accuracy | Kappa | Kappa M | F1 macro |
|---|---|---|---:|---:|---:|---:|
| Covertype | Bandit | accuracy | 60.47 | 52.23 | 43.42 | 58.70 |
| Covertype | Bandit | kappa / kappa_m / f1_score | **70.15** | **64.11** | **57.27** | **69.01** |
| Covertype | SuccessiveHalving | accuracy | 77.59 | 72.89 | 67.93 | 77.23 |
| Covertype | SuccessiveHalving | kappa | 77.65 | 72.96 | 68.01 | 77.27 |
| Electricity | Bandit | accuracy | **87.32** | **74.17** | **71.00** | **87.09** |
| Electricity | Bandit | kappa | 87.01 | 73.52 | 70.29 | 86.76 |
| Electricity | Bandit | f1_score | 86.72 | 72.94 | 69.62 | 86.47 |
| Electricity | Bandit | kappa_m | 84.97 | 69.21 | 65.62 | 84.59 |
| Electricity | SuccessiveHalving | any | 88.24–88.25 | 76.07–76.08 | 73.11–73.12 | 88.04 |

* **Bandit on Covertype** (7 highly imbalanced classes): selecting by kappa or
  F1 improves every metric by almost 10 points, accuracy included.
* **Bandit on Electricity** (2 nearly balanced classes): accuracy is the
  best; kappa_m is 2.4 points worse.
* **SuccessiveHalving** barely changes: the long rounds end up choosing the
  same tree with any metric.

There is no metric that is better in general: trying kappa or F1 pays off
when the classes are imbalanced.
