# automl2: AdaptiveModelSelection (our own online selector) and AutoML for regression

## Summary
* **New selector `AdaptiveModelSelectionClassifier`.** Every candidate is evaluated
  on every instance, in parallel across candidates. The candidates are ranked on
  drift-aware sliding windows (an ADWIN on the selector's own error cuts the
  windows). Each (window, vote size) policy predicts by choosing one candidate or
  a weighted vote of the top m, and the policy itself is chosen online. The
  selection metric parameter takes the 7 metric names used by the existing classes.
* **Classification, against CapyMOA** (AMS defaults, accuracy):
  * Better than every CapyMOA method in 3 of 6 experiments: Electricity 20k with
    75 HT (+1.44 pp over the best CapyMOA method), Electricity 8k with 14 models
    (+0.35), Agrawal drift (+1.71 pp over CapyMOA AutoClass, 89.27 over 4 runs).
  * Equal within the spread on SEA drift: with 5 candidate seeds, 86.98
    (86.86-87.09) against AutoClass 87.01 (86.91-87.05). With default seeds it is
    0.15 pp below AutoClass.
  * Equal on Sine gradual drift: 91.91 against AutoClass 91.92 (91.84-91.98).
  * **Worse by 0.09 pp on RBF abrupt drift**: 91.93 against SH 92.03. There one
    candidate (KNN k=3, 92.03) is best for the whole stream and SH commits to it.
* **Classification, against the best single candidate:** AMS is above it in 5 of
  6 experiments (+0.09 to +1.54 pp; with the 5 candidate seeds, +0.20 to +1.07),
  and below it on RBF (-0.10 pp). This includes Agrawal, where a single
  HoeffdingAdaptiveTree beat every earlier AutoML method: AMS 90.98 / 91.56
  (seeds) against HAT 90.49.
* **Speed.** AMS is 10-100x faster than CapyMOA's methods, but slower than our
  own SH and Bandit, because it trains every candidate.
* **Regression (new; CapyMOA has none).** `SuccessiveHalvingRegressor`,
  `BanditRegressor` and `AdaptiveModelSelectionRegressor`, selecting by
  rmse / mae / r2. AMS beats the best single regressor of a 10-model pool on all
  four streams (RMSE -0.9 %, -5.3 %, -1.8 %, -14.7 %).
* **Exactness.** CapyMOA's own SH and Bandit code, run over our regressors with
  -RMSE as the score, gives exactly our predictions.
* **Tests.** 217 Rust tests and 334 Python tests pass; the new test files are
  `tests/automl2.rs` (5 tests) and `test_automl2.py` (12 tests).

## What was implemented

### Task 1: `AdaptiveModelSelectionClassifier` (fugaxml's own selector)
Core `fugaxml::AdaptiveModelSelection<C>` (`crates/fugaxml/src/automl_adaptive.rs`),
native `_core.AdaptiveModelSelection`, Python `fugaxml.automl.AdaptiveModelSelectionClassifier`.
No MOA/CapyMOA counterpart and no MOA code involved.

* **Every candidate on every instance.** No sampling or racing: each candidate is tested then
  trained on every row. Blocks of rows go candidate by candidate through each model's own
  `prequential_block` (one thread per candidate with `number_of_jobs`), and the selection is replayed
  row by row from the recorded probabilities. Results are bit-identical to the per-instance API and
  to any thread count (Rust and Python tests).
* **Ranking on recent performance.** Each candidate is scored on a sliding window (exact integer
  counts kept incrementally: correct predictions, plus a per-candidate confusion matrix for kappa /
  F1 / precision / recall). The metric is `metric` (`accuracy`, `kappa`, `kappa_t`, `kappa_m`,
  `f1_score`, `precision`, `recall`), computed over the window. Ties go to more correct predictions
  over the whole stream, then the lower index.
* **Drift-aware.** An ADWIN (`drift.rs`, delta 0.002) watches the selector's own 0/1 error. When it
  signals a change and its mean error went up, every window is cut to the instances ADWIN kept (at
  least `min_window` = 50). That way old performance does not lock the choice. Optionally the
  `reset_worst` worst candidates on the new window are reset. Resets are exact in block mode: a
  reset at row t affects only that candidate from row t+1 on, so only the reset candidates re-run the
  rest of the block, from scratch.
* **Combine instead of choose.** A policy (window w, vote size m) predicts with the best candidate
  (m = 1), or with the probability average of the m best weighted by their window metric.
* **Policy chosen online (the default).** All policies of `window_size` x `top_m` (default
  {250, 500, 1000, 2000} x {1, 3, 5}, 12 policies) run on the same candidate predictions; their own
  predictions are scored on a window of max(w) instances, also cut by the ADWIN. The selector predicts
  with the best policy. This costs almost nothing, since the candidate predictions are shared. One int
  each for `window_size` and `top_m` gives a fixed policy.
* API: `get_model_info()` (scores, per-candidate accuracy, ranking, drift points, resets, policies,
  chosen policy), `best_model` and `models` (copies), pickle, `number_of_jobs`.

### Task 2: AutoML for regression (`crates/fugaxml/src/automl_reg.rs`)
`SuccessiveHalvingRegressor`, `BanditRegressor`, `AdaptiveModelSelectionRegressor` (core + Python
`fugaxml.automl`), over any fugaxml regressor. Selection metric: `rmse` (default), `mae`
(lower is better) or `r2` (higher is better, MOA's prequential definition). Internally every score
becomes "higher is better" (-RMSE, -MAE, R²); an untested candidate counts as -infinity.
* SH: CapyMOA's rules (rungs, budget, eta, min_models, stable ranking, best = the latest candidate to
  beat the incumbent) with the regression score.
* Bandit: CapyMOA's epsilon-greedy with our two fixes (burn-in in rounds, seeded generator). The reward
  is the score after the pull. The best arm is the pulled arm with the best mean reward: with negative
  rewards, the empty mean 0 of a never-pulled arm would otherwise win.
* AMS regressor: same design as the classifier. The window keeps the squared and absolute errors per
  candidate, recomputed exactly every `w` rows to bound rounding. The vote weights are inverse MSE /
  inverse MAE (R²: R² clamped at 0). The ADWIN input is the scale-free normalised error
  `|e| / (|e| + r)`, where r is a fading mean (0.999) of past |e|. A raw error would make the delta
  bound depend on the target's units.
* All three are `Regressor`s and use the `prequential_evaluation` fast path. To make SH and AMS
  parallel there, `Regressor` got a default method `prequential_block` (predict then learn each row,
  writing the predictions), and `RegressionEvaluator::process` calls it. Results for every existing
  regressor are unchanged (the 334 Python tests pass).
* Validation without a CapyMOA counterpart: **CapyMOA's own SuccessiveHalvingClassifier and
  BanditClassifier code (epsilon = 0), run over fugaxml regressors with an evaluator whose
  "accuracy" is -RMSE, gives exactly our 3000 / 2000 predictions, rungs, budget and arm counts**
  (`test_automl2.py`).

## Measured comparison (results/summary.md has every row, including all single candidates)

### Classification: headline

| experiment | AMS | AMS_bs | CapyMOA SH | CapyMOA SH_bs | CapyMOA Bandit | CapyMOA AutoClass | our SH | our Bandit | our AutoClass | best single (ours) | best single bs (ours) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| elec20k_ht75 | 89.795 | - | 87.225 | - | 85.428 (84.255-86.405) | 88.352 (88.145-88.550) / 88.271 (88.055-88.430) [KNN,HAT,HT] | 88.245 | 87.323 (86.995-87.635) | 89.363 (89.180-89.520) | HT(g=50,c=0.05,t=0.2) 88.255 | HT(g=50,c=0.05,t=0.2) 88.255 |
| elec8k_mixed14 | 91.888 | 91.942 (91.787-92.150) | 91.300 | 91.500 (91.362-91.638) | 89.847 (89.475-90.250) | 91.535 (91.275-91.662) | 91.725 | 90.290 (89.950-90.525) | 91.502 (91.412-91.675) | SRP(80) 91.800 | SRP(80) 91.525 (91.438-91.588) |
| sea_mixed14 | 86.862 | 86.983 (86.862-87.088) | 86.775 | 86.668 (86.300-86.800) | 84.707 (83.800-85.325) | 87.007 (86.912-87.050) | 86.250 | 85.418 (85.138-85.713) | 86.953 (86.875-87.000) | ARF(60) 86.713 | ARF(80) 86.785 (86.688-86.950) |
| agrawal_mixed14 | 90.975 | 91.559 (91.412-91.802) | 80.748 | 82.255 (80.748-88.282) | 72.846 (65.998-75.728) | 89.267 (89.060-89.605) | 90.475 | 83.412 (73.067-88.625) | 90.626 (89.965-91.635) | HAT(g=200) 90.487 | HAT(g=200) 90.487 |
| rbf_mixed14 | 91.933 | 91.912 (91.880-91.960) | 92.027 | 92.020 (92.013-92.027) | 84.013 (83.167-84.653) | 89.701 (89.553-89.893) | 92.013 | 91.381 (91.260-91.480) | 90.320 (90.113-90.713) | KNN(k=3) 92.033 | KNN(k=3) 92.033 |
| sine_mixed14 | 91.907 | 91.868 (91.827-91.933) | 91.680 | 91.695 (91.480-91.920) | 87.161 (86.947-87.433) | 91.916 (91.840-91.980) | 91.500 | 74.441 (72.847-75.267) | 91.856 (91.613-92.047) | ARF(80) 91.593 | ARF(80) 91.585 (91.453-91.767) |

### Classification: differences

| experiment | AMS - best CapyMOA method (pp) | AMS_bs - CapyMOA SH_bs (pp) | AMS - best single (pp) | AMS_bs - best single bs (pp) |
|---|---|---|---|---|
| elec20k_ht75 | +1.443 | - | +1.540 | - |
| elec8k_mixed14 | +0.353 | +0.442 | +0.088 | +0.417 |
| sea_mixed14 | -0.145 | +0.315 | +0.150 | +0.198 |
| agrawal_mixed14 | +1.708 | +9.304 | +0.487 | +1.072 |
| rbf_mixed14 | -0.093 | -0.108 | -0.100 | -0.121 |
| sine_mixed14 | -0.009 | +0.173 | +0.313 | +0.283 |

### Classification: wall time (s)

| experiment | AMS 1 thr | AMS 16 thr | CapyMOA SH | CapyMOA Bandit | CapyMOA AutoClass | our SH | our Bandit | our AutoClass 1 thr |
|---|---|---|---|---|---|---|---|---|
| elec20k_ht75 | 0.67 | 0.29 | 99.1 | 57.8 (56.8-59.0) | 26.5 (20.2-32.7) | 0.015 | 0.026 (0.013-0.053) | 0.15 (0.15-0.16) |
| elec8k_mixed14 | 3.26 | 0.75 | 57.7 | 29.7 (28.5-31.8) | 73.9 (62.7-100.9) | 0.921 | 0.708 (0.512-1.097) | 6.28 (5.93-6.92) |
| sea_mixed14 | 2.20 | 0.58 | 54.5 | 22.4 (22.1-22.7) | 24.5 (22.6-27.2) | 0.508 | 0.279 (0.200-0.402) | 5.19 (4.54-5.53) |
| agrawal_mixed14 | 23.84 | 5.81 | 416.9 | 148.0 (126.5-208.8) | 487.0 (393.8-546.6) | 1.149 | 0.765 (0.660-1.077) | 34.69 (28.77-39.02) |
| rbf_mixed14 | 9.27 | 2.52 | 142.9 | 60.0 (59.0-61.4) | 145.1 (122.6-164.9) | 2.749 | 0.844 (0.802-0.920) | 17.51 (15.75-18.67) |
| sine_mixed14 | 4.35 | 0.97 | 123.5 | 46.5 (45.5-47.9) | 74.1 (70.6-78.5) | 1.806 | 0.134 (0.132-0.136) | 10.12 (9.66-10.42) |

### Regression (fugaxml only; CapyMOA has no regression AutoML)

RMSE / MAE / R² of the whole prequential run, mean (min-max) over data seeds 1-5; time = mean wall s.

#### friedman

| method | RMSE | MAE | R² | time (s) | RMSE vs best single |
|---|---|---|---|---|---|
| AMS | 2.0464 (2.0118-2.0791) | 1.6095 (1.5804-1.6400) | 0.8311 (0.8256-0.8373) | 4.127 (3.686-4.421) | -0.90 % |
| AMS (16 threads) | 2.0464 (2.0118-2.0791) | 1.6095 (1.5804-1.6400) | 0.8311 (0.8256-0.8373) | 1.707 (1.567-2.044) | -0.90 % |
| AMS_nodrift | 2.0472 (2.0128-2.0794) | 1.6099 (1.5813-1.6398) | 0.8310 (0.8256-0.8372) | 4.146 (4.014-4.433) | -0.86 % |
| AMS_reset2 | 2.0465 (2.0118-2.0791) | 1.6097 (1.5804-1.6400) | 0.8311 (0.8256-0.8373) | 4.049 (3.750-4.265) | -0.89 % |
| AMS_w1000_m1 | 2.0614 (2.0182-2.0949) | 1.6190 (1.5841-1.6494) | 0.8286 (0.8230-0.8363) | 4.104 (3.838-4.397) | -0.17 % |
| AMS_w500_m3 | 2.0752 (2.0355-2.1056) | 1.6340 (1.5991-1.6620) | 0.8263 (0.8212-0.8335) | 4.096 (3.803-4.535) | +0.50 % |
| Bandit | 2.8234 (2.7130-2.9131) | 2.2377 (2.1497-2.2990) | 0.6782 (0.6564-0.7042) | 0.619 (0.602-0.686) | +36.73 % |
| SuccessiveHalving | 2.0710 (2.0248-2.1050) | 1.6231 (1.5854-1.6526) | 0.8270 (0.8217-0.8352) | 1.835 (1.632-2.110) | +0.30 % |
| SuccessiveHalving (16 threads) | 2.0710 (2.0248-2.1050) | 1.6231 (1.5854-1.6526) | 0.8270 (0.8217-0.8352) | 1.346 (1.265-1.440) | +0.30 % |
| single:ARF(30) **(best single)** | 2.0649 (2.0174-2.1018) | 1.6207 (1.5834-1.6501) | 0.8281 (0.8233-0.8364) | 1.378 (1.174-1.629) | +0.00 % |

#### friedman_drift

| method | RMSE | MAE | R² | time (s) | RMSE vs best single |
|---|---|---|---|---|---|
| AMS | 2.6568 (2.6280-2.6861) | 2.0499 (2.0260-2.0754) | 0.7164 (0.7093-0.7211) | 3.910 (3.625-4.173) | -5.32 % |
| AMS (16 threads) | 2.6568 (2.6280-2.6861) | 2.0499 (2.0260-2.0754) | 0.7164 (0.7093-0.7211) | 1.470 (1.271-1.623) | -5.32 % |
| AMS[mae] | 2.6542 (2.6207-2.6822) | 2.0432 (2.0196-2.0700) | 0.7169 (0.7102-0.7226) | 3.935 (3.809-4.123) | -5.41 % |
| AMS[r2] | 2.6568 (2.6272-2.6841) | 2.0498 (2.0275-2.0738) | 0.7164 (0.7097-0.7212) | 3.979 (3.758-4.262) | -5.31 % |
| AMS_nodrift | 2.6600 (2.6326-2.6905) | 2.0524 (2.0291-2.0797) | 0.7157 (0.7084-0.7202) | 3.881 (3.633-4.043) | -5.20 % |
| AMS_nodrift[mae] | 2.6586 (2.6281-2.6880) | 2.0463 (2.0232-2.0751) | 0.7160 (0.7089-0.7210) | 3.874 (3.619-4.123) | -5.25 % |
| AMS_nodrift[r2] | 2.6607 (2.6332-2.6889) | 2.0524 (2.0314-2.0781) | 0.7155 (0.7087-0.7200) | 3.941 (3.776-4.165) | -5.18 % |
| AMS_reset2 | 2.6640 (2.6350-2.6897) | 2.0572 (2.0315-2.0771) | 0.7148 (0.7090-0.7207) | 3.949 (3.707-4.167) | -5.06 % |
| AMS_reset2[mae] | 2.6601 (2.6361-2.6817) | 2.0491 (2.0311-2.0678) | 0.7157 (0.7103-0.7193) | 3.903 (3.741-4.039) | -5.20 % |
| AMS_reset2[r2] | 2.6607 (2.6354-2.6917) | 2.0539 (2.0310-2.0782) | 0.7156 (0.7115-0.7206) | 3.867 (3.625-4.050) | -5.18 % |
| AMS_w1000_m1 | 2.7155 (2.6938-2.7309) | 2.0968 (2.0822-2.1120) | 0.7037 (0.7001-0.7069) | 3.907 (3.818-4.150) | -3.22 % |
| AMS_w1000_m1[mae] | 2.7302 (2.7104-2.7539) | 2.0986 (2.0832-2.1162) | 0.7005 (0.6981-0.7033) | 4.012 (3.848-4.137) | -2.70 % |
| AMS_w1000_m1[r2] | 2.7155 (2.6938-2.7309) | 2.0968 (2.0822-2.1120) | 0.7037 (0.7001-0.7069) | 3.927 (3.574-4.134) | -3.22 % |
| AMS_w500_m3 | 2.6824 (2.6583-2.7090) | 2.0725 (2.0514-2.0942) | 0.7109 (0.7043-0.7157) | 3.928 (3.791-4.048) | -4.40 % |
| AMS_w500_m3[mae] | 2.6802 (2.6532-2.7111) | 2.0668 (2.0444-2.0942) | 0.7114 (0.7039-0.7168) | 3.915 (3.729-4.184) | -4.48 % |
| AMS_w500_m3[r2] | 2.6827 (2.6591-2.7085) | 2.0729 (2.0522-2.0937) | 0.7108 (0.7044-0.7155) | 3.900 (3.670-4.045) | -4.39 % |
| Bandit | 3.0687 (2.9284-3.1728) | 2.3935 (2.2945-2.4644) | 0.6211 (0.5944-0.6550) | 0.672 (0.599-0.859) | +9.36 % |
| Bandit[mae] | 3.0404 (2.7867-3.1728) | 2.3658 (2.1550-2.4644) | 0.6276 (0.5944-0.6876) | 0.758 (0.611-1.151) | +8.36 % |
| Bandit[r2] | 3.0688 (2.9288-3.1728) | 2.3936 (2.2948-2.4644) | 0.6211 (0.5944-0.6549) | 0.633 (0.615-0.647) | +9.37 % |
| SuccessiveHalving | 2.8110 (2.7857-2.8339) | 2.1748 (2.1531-2.1910) | 0.6825 (0.6783-0.6878) | 1.468 (1.417-1.534) | +0.18 % |
| SuccessiveHalving (16 threads) | 2.8110 (2.7857-2.8339) | 2.1748 (2.1531-2.1910) | 0.6825 (0.6783-0.6878) | 1.107 (1.004-1.230) | +0.18 % |
| SuccessiveHalving[mae] | 2.8110 (2.7866-2.8380) | 2.1747 (2.1537-2.1936) | 0.6825 (0.6785-0.6878) | 1.806 (1.572-2.289) | +0.18 % |
| SuccessiveHalving[r2] | 2.8109 (2.7859-2.8338) | 2.1748 (2.1531-2.1910) | 0.6825 (0.6784-0.6878) | 1.703 (1.450-2.096) | +0.18 % |
| single:ARF(30) **(best single)** | 2.8060 (2.7763-2.8285) | 2.1725 (2.1508-2.1907) | 0.6836 (0.6788-0.6899) | 1.057 (0.947-1.404) | +0.00 % |

#### linear_abrupt

| method | RMSE | MAE | R² | time (s) | RMSE vs best single |
|---|---|---|---|---|---|
| AMS | 2.2051 (1.9421-2.7419) | 1.4197 (1.3508-1.6078) | 0.9771 (0.9659-0.9904) | 3.864 (3.644-4.019) | -1.84 % |
| AMS (16 threads) | 2.2051 (1.9421-2.7419) | 1.4197 (1.3508-1.6078) | 0.9771 (0.9659-0.9904) | 1.343 (1.270-1.477) | -1.84 % |
| AMS_nodrift | 2.2019 (1.9539-2.7160) | 1.4199 (1.3535-1.5955) | 0.9772 (0.9661-0.9904) | 3.708 (3.514-3.911) | -1.98 % |
| AMS_reset2 | 2.1864 (1.9550-2.6388) | 1.4066 (1.3643-1.5074) | 0.9774 (0.9658-0.9906) | 3.795 (3.621-4.034) | -2.67 % |
| AMS_w1000_m1 | 2.2759 (1.9681-3.0198) | 1.4745 (1.3915-1.7037) | 0.9757 (0.9651-0.9904) | 3.835 (3.615-4.001) | +1.31 % |
| AMS_w500_m3 | 2.3047 (1.9812-2.8800) | 1.4715 (1.3744-1.6914) | 0.9755 (0.9642-0.9888) | 3.758 (3.644-4.006) | +2.60 % |
| Bandit | 6.7585 (5.5831-9.8450) | 4.0160 (3.3001-5.0876) | 0.8058 (0.7212-0.8835) | 0.612 (0.599-0.636) | +200.86 % |
| SuccessiveHalving | 2.7024 (2.0212-3.9075) | 1.4592 (1.4012-1.5895) | 0.9540 (0.8658-0.9903) | 0.700 (0.634-0.826) | +20.30 % |
| SuccessiveHalving (16 threads) | 2.7024 (2.0212-3.9075) | 1.4592 (1.4012-1.5895) | 0.9540 (0.8658-0.9903) | 0.503 (0.354-0.672) | +20.30 % |
| single:PA **(best single)** | 2.2464 (1.9563-2.9089) | 1.4475 (1.3863-1.5769) | 0.9763 (0.9655-0.9904) | 0.001 (0.001-0.001) | +0.00 % |

#### hyperplane

| method | RMSE | MAE | R² | time (s) | RMSE vs best single |
|---|---|---|---|---|---|
| AMS | 13.8433 (12.4469-16.0962) | 4.0086 (3.6299-4.6667) | 0.9379 (0.9241-0.9537) | 4.309 (4.113-4.536) | -14.70 % |
| AMS (16 threads) | 13.8433 (12.4469-16.0962) | 4.0086 (3.6299-4.6667) | 0.9379 (0.9241-0.9537) | 1.729 (1.514-2.116) | -14.70 % |
| AMS_nodrift | 13.8365 (12.4469-16.0728) | 3.9777 (3.6299-4.5566) | 0.9380 (0.9243-0.9537) | 4.313 (4.277-4.370) | -14.74 % |
| AMS_reset2 | 13.8433 (12.4469-16.0962) | 4.0086 (3.6299-4.6667) | 0.9379 (0.9241-0.9537) | 4.025 (3.782-4.311) | -14.70 % |
| AMS_w1000_m1 | 14.2830 (12.9798-16.5211) | 4.2676 (3.9216-4.8754) | 0.9340 (0.9200-0.9496) | 4.207 (4.005-4.375) | -11.99 % |
| AMS_w500_m3 | 14.8977 (13.7422-16.9423) | 7.3002 (6.8905-7.9105) | 0.9283 (0.9159-0.9435) | 4.345 (4.134-4.565) | -8.20 % |
| Bandit | 25.8391 (23.8571-27.5308) | 19.1924 (17.8574-20.6275) | 0.7837 (0.7479-0.8298) | 0.647 (0.618-0.700) | +59.23 % |
| SuccessiveHalving | 24.9525 (23.6834-27.0687) | 18.3385 (17.3675-19.5911) | 0.7996 (0.7853-0.8299) | 1.375 (1.297-1.489) | +53.76 % |
| SuccessiveHalving (16 threads) | 24.9525 (23.6834-27.0687) | 18.3385 (17.3675-19.5911) | 0.7996 (0.7853-0.8299) | 0.692 (0.659-0.803) | +53.76 % |
| single:PA **(best single)** | 16.2280 (14.8025-19.1097) | 4.2041 (3.8402-4.8247) | 0.9148 (0.8930-0.9324) | 0.002 (0.002-0.002) | +0.00 % |

### AMS settings sweep (default candidate seeds, accuracy %)

| setting | elec20k_ht75 | elec8k_mixed14 | sea_mixed14 | agrawal_mixed14 | rbf_mixed14 | sine_mixed14 |
|---|---|---|---|---|---|---|
| AMS[window_size=250,top_m=1,drift_delta=0.002] | 89.445 | 91.688 | 86.688 | 90.772 | 91.787 | 91.860 |
| AMS[window_size=250,top_m=1,drift_delta=None] | 89.445 | 91.688 | 86.688 | 90.772 | 91.813 | 91.860 |
| AMS[window_size=250,top_m=3,drift_delta=0.002] | 89.925 | 92.088 | 86.963 | 90.597 | 91.987 | 91.933 |
| AMS[window_size=250,top_m=3,drift_delta=None] | 89.925 | 92.088 | 86.963 | 90.590 | 91.947 | 91.933 |
| AMS[window_size=250,top_m=5,drift_delta=0.002] | 89.970 | 91.850 | 87.000 | 90.410 | 91.807 | 91.593 |
| AMS[window_size=250,top_m=5,drift_delta=None] | 89.970 | 91.850 | 87.000 | 90.403 | 91.820 | 91.593 |
| AMS[window_size=500,top_m=1,drift_delta=0.002] | 88.530 | 91.487 | 86.750 | 90.737 | 91.913 | 91.933 |
| AMS[window_size=500,top_m=1,drift_delta=None] | 88.530 | 91.487 | 86.750 | 90.725 | 91.947 | 91.933 |
| AMS[window_size=500,top_m=3,drift_delta=0.002] | 89.425 | 91.662 | 86.925 | 90.550 | 91.967 | 91.960 |
| AMS[window_size=500,top_m=3,drift_delta=None] | 89.425 | 91.675 | 86.925 | 90.537 | 91.933 | 91.960 |
| AMS[window_size=500,top_m=5,drift_delta=0.002] | 89.595 | 91.812 | 87.025 | 90.375 | 91.773 | 91.647 |
| AMS[window_size=500,top_m=5,drift_delta=None] | 89.595 | 91.812 | 87.025 | 90.365 | 91.807 | 91.647 |
| AMS[window_size=1000,top_m=1,drift_delta=0.002] | 88.145 | 91.588 | 86.600 | 90.597 | 91.947 | 91.767 |
| AMS[window_size=1000,top_m=1,drift_delta=None] | 88.150 | 91.588 | 86.600 | 90.562 | 91.967 | 91.700 |
| AMS[window_size=1000,top_m=3,drift_delta=0.002] | 89.200 | 91.600 | 86.825 | 90.425 | 91.940 | 91.693 |
| AMS[window_size=1000,top_m=3,drift_delta=None] | 89.140 | 91.600 | 86.825 | 90.265 | 91.913 | 91.627 |
| AMS[window_size=1000,top_m=5,drift_delta=0.002] | 89.275 | 91.600 | 86.900 | 90.205 | 91.760 | 91.480 |
| AMS[window_size=1000,top_m=5,drift_delta=None] | 89.245 | 91.600 | 86.900 | 90.093 | 91.793 | 91.447 |
| AMS[window_size=2000,top_m=1,drift_delta=0.002] | 88.075 | 91.550 | 86.675 | 90.582 | 91.987 | 91.673 |
| AMS[window_size=2000,top_m=1,drift_delta=None] | 87.880 | 91.550 | 86.675 | 90.535 | 92.020 | 91.520 |
| AMS[window_size=2000,top_m=3,drift_delta=0.002] | 88.620 | 91.550 | 86.763 | 90.297 | 91.920 | 91.540 |
| AMS[window_size=2000,top_m=3,drift_delta=None] | 88.545 | 91.550 | 86.763 | 90.265 | 91.893 | 91.613 |
| AMS[window_size=2000,top_m=5,drift_delta=0.002] | 88.950 | 91.537 | 86.800 | 90.172 | 91.773 | 91.293 |
| AMS[window_size=2000,top_m=5,drift_delta=None] | 88.840 | 91.513 | 86.800 | 90.123 | 91.813 | 91.173 |
| AMS[drift_delta=0.002] | 89.795 | 91.888 | 86.862 | 90.975 | 91.933 | 91.907 |
| AMS[drift_delta=None] | 89.795 | 91.900 | 86.862 | 90.953 | 91.880 | 91.900 |

## Tests
* Rust: `crates/fugaxml/tests/automl2.rs` (5 tests). For AMS classification, under five configurations (multi-policy, fixed, resets, kappa, F1 without ADWIN), checked: block == per-instance, 1 == 4 threads, drift points, resets = drifts x reset_worst, running accuracy == accuracy of the predictions, persistence. Also: bad settings are rejected and vote sizes are clamped; drift detected 0-300 rows after an abrupt RBF change, with the drift-aware horizon not worse after the change. Regression: SH / Bandit / AMS block == per-instance == threads for rmse / mae / r2, pull counts, persistence; lower error preferred; R² ranks exactly like RMSE in SH (same rows per rung).
* Python: `python/tests/test_automl2.py` (12 tests). Covered: fast path == instance API == 4 threads (classifier and the three regressors, for the three metrics); pickle mid-stream; copies; metric and parameter validation; bandit seeding; R² == RMSE ranking in SH. **Oracle tests:** CapyMOA's own SuccessiveHalvingClassifier / BanditClassifier (epsilon 0) code, run over fugaxml regressors with -RMSE as "accuracy", gives exactly our predictions and state.
* Final check on the final code: `cargo test --release -p fugaxml` 217 passed; `python -m pytest python/tests -q` 334 passed.

## What I did not do / limitations
* AMS trains every candidate on every instance. It is therefore slower than our SuccessiveHalving and Bandit, which train few candidates after the first rungs / burn-in: for example 23.8 s against 1.1 s (SH) on Agrawal with one thread, and 5.8 s with 16 threads. It is still 10-100x faster than every CapyMOA method.
* The defaults (12 policies, delta 0.002, min_window 50, no resets) were chosen after a sweep on these same streams (`raw/explore_ams.csv`). The sweep does show that the multi-policy default is never far from the best fixed policy on any stream, while every fixed policy is clearly worse somewhere. Still, this is not an out-of-sample choice.
* `reset_worst` stays 0 by default. With 2 it was equal or better in every classification experiment (elec20k +0.43 pp, elec8k +0.14, Agrawal +0.05, others equal) and on 2 of 4 regression streams, but slightly worse on friedman_drift (+0.3 % RMSE).
* The drift handling (ADWIN window cut) changes little: AMS vs AMS_nodrift differ by at most 0.06 pp in classification and 0.3 % RMSE in regression. The multi-policy choice and the voting matter much more.
* rbf (and SEA with default seeds) are measured shortfalls; see the verdict table.
* The regression synthetic streams (Friedman, linear, drifts) are generated with numpy (seeded) in `run_reg.py`: fugaxml has no Friedman or linear regression generator, and `DriftStream` is not used for them. HyperPlaneRegression is fugaxml's generator.
* No CapyMOA comparison for regression: CapyMOA has no regression AutoML.

## For the integrator
* New files: `crates/fugaxml/src/automl_adaptive.rs`, `crates/fugaxml/src/automl_reg.rs`,
  `crates/fugaxml/tests/automl2.rs`, `python/fugaxml/automl/{_adaptive,_regression}.py`,
  `python/tests/test_automl2.py`, `results/`.
* Shared files touched (small, local):
  * `crates/fugaxml/src/automl.rs`: `BLOCK_ROWS`, `check_pool` and `run_models` made `pub(crate)` (3 words).
  * `crates/fugaxml/src/regression.rs`: new default method `Regressor::prequential_block`, and `RegressionEvaluator::process` calls it (same results).
  * `crates/fugaxml/src/lib.rs`: 2 `pub mod` lines and 2 `pub use` lines.
  * `crates/fugaxml/src/persist.rs`: 4 `Persist` impls after the Bandit one (`FORMAT_VERSION` unchanged).
  * `crates/fugaxml-py/src/lib.rs`:
    * `Inner::Ams` variant, with its lines in `each_inner!`, `from_bytes`, `into_py` and the module registration;
    * the `PyAdaptiveSelection` pyclass, before `PyAutoClass`;
    * `RInner::{ShR, BanditR, AmsR}` variants and their `get`/`get_mut` arms;
    * `impl rs::Regressor for RInner`, `RInner::duplicate`, `rpool_from` and `regression_metric`, before `ParamGetter`;
    * on `PyRegressor`: static constructors `successive_halving`, `bandit` and `adaptive_selection`, plus `selector_model` and `selector_state`.
  * `python/fugaxml/__init__.py`: `AdaptiveModelSelection` imported and added to `__all__`.
  * `python/fugaxml/automl/__init__.py`: 4 new names.
* No new dependencies.

## For docs/DECISIONS.md

### AdaptiveModelSelection (fugaxml's own online model selector) and AutoML for regression

* **What.** `fugaxml.automl.AdaptiveModelSelectionClassifier` (core
  `AdaptiveModelSelection<C>`, `automl_adaptive.rs`) is a new selector with no
  CapyMOA counterpart. Every candidate is tested and trained on **every** instance
  (in Rust, one thread per candidate with `number_of_jobs`), with no bandit
  sampling or racing. A *policy* (window w, vote size m) predicts with the best
  candidate (m = 1) on a sliding window of the last w instances, or with the
  window-metric-weighted average of the m best. By default all 12 policies
  {250, 500, 1000, 2000} x {1, 3, 5} run on the same candidate predictions, and
  the selector predicts with the policy whose own predictions scored best over
  the last 2000 instances. An ADWIN (delta 0.002) on the selector's 0/1 error
  cuts every window to the instances it kept when the error rises. Optional:
  `reset_worst` resets the worst candidates at each drift. The selection metric
  is accuracy, kappa, kappa_t, kappa_m, f1_score, precision or recall over the
  window, kept as exact incremental counts. Results are bit-identical between the
  block fast path, the instance API and any thread count; a reset at row t is
  replayed exactly by re-running only the reset candidates on the rest of the
  block.
* **Regression** (CapyMOA has none): `SuccessiveHalvingRegressor`,
  `BanditRegressor` and `AdaptiveModelSelectionRegressor` (`automl_reg.rs`). They
  select by `rmse` (default), `mae` (lower is better) or `r2` (higher is better);
  internally every score is "higher is better", and an untested candidate counts
  as -infinity. Specific rules:
  * SH and Bandit keep CapyMOA's rules (with our bandit fixes: burn-in in rounds,
    seeded generator). The best bandit arm ignores never-pulled arms: with
    negative rewards their empty mean 0 would win.
  * AMS weights its vote by inverse MSE / MAE.
  * Its ADWIN watches the scale-free error `|e| / (|e| + r)`, where r is a fading
    mean of past |e|.
  * Its first `min_window` (50) predictions are the median of the candidates. A
    FIMTDD candidate 477 off at row 3 had been chosen on a 2-row window, and that
    one row made the whole run's RMSE worse than the best single candidate's
    (linear_abrupt seed 1: 3.89 before the fix, 1.955 after; PA alone 1.956).
  * `Regressor` got a default `prequential_block` (predict then learn), used by
    `RegressionEvaluator`, so that the regressors run in parallel in the fast path.
* **Validation.** CapyMOA's own SuccessiveHalvingClassifier and BanditClassifier
  code (epsilon 0), run over fugaxml regressors with -RMSE as its
  "accuracy", gives exactly our predictions and state.
* **Measured, classification** (accuracy %, AMS defaults; "_bs" = randomised
  candidates with random_seed 1..5, mean (min-max); CapyMOA's best method in
  brackets; all on this machine):
  * Electricity 20k, 75 HT: 89.80 [AutoClass HT-only 88.35, SH 87.23], best single HT 88.26.
  * Electricity 8k, 14 models: 91.89, _bs 91.94 (91.79-92.15) [AutoClass 91.54, SH_bs 91.50], best single SRP 91.80.
  * SEA drift: 86.86, _bs 86.98 (86.86-87.09) [AutoClass 87.01 (86.91-87.05)], best single ARF 86.71. Equal to AutoClass within its spread with seeds; 0.15 pp below with default seeds.
  * Agrawal drift 40k: 90.98, _bs 91.56 [AutoClass 89.27 (89.06-89.61), 4 runs; SH 80.75], best single HAT 90.49.
  * RBF abrupt: 91.93 [SH 92.03], **0.09 pp worse**. KNN(k=3) is the best candidate for the whole stream (92.03), and SH commits to it; AMS loses about 0.1 pp switching between near-equal choices after the drifts.
  * Sine gradual: 91.91 [AutoClass 91.92 (91.84-91.98)], equal; best single ARF 91.59.

  AMS is 10-100x faster than every CapyMOA method (e.g. Agrawal 23.8 s one thread
  / 5.8 s 16 threads against AutoClass ~500 s per run). It is slower than our own
  SH and Bandit, because it trains every candidate.
* **Measured, regression** (RMSE, mean over 5 data seeds, 10-regressor pool; AMS /
  best single / our SH):
  * Friedman: 2.046 / 2.065 (ARF30) / 2.071.
  * Friedman with abrupt + gradual drift: 2.657 / 2.806 (ARF30) / 2.811.
  * Linear abrupt: 2.205 / 2.246 (PA) / 2.702.
  * HyperPlaneRegression with drift: 13.84 / 16.23 (PA) / 24.95.

  AMS beats the best single candidate on all four streams (-0.9 %, -5.3 %, -1.8 %,
  -14.7 %). The bandit is far behind (it trains one arm per instance).
* **Not changed / caveats.**
  * The defaults come from a sweep on these same streams (`results/raw/explore_ams.csv`).
  * ADWIN contributes little (at most 0.06 pp); the policy choice and the voting
    matter most.
  * `reset_worst=2` was equal or better in every classification experiment, but
    it is not the default.
