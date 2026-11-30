# AutoML comparison: fugaxml vs CapyMOA 0.15.1

Accuracy in %, mean over runs (min-max); time = wall seconds of `prequential_evaluation` (stream reading + test-then-train; model construction excluded), mean over runs.

## exp1 (electricity, 20000 instances)

| method | fugaxml acc | rs time (s) | rs runs | CapyMOA acc | CapyMOA time (s) | CapyMOA runs | diff (pp) | speed-up |
|---|---|---|---|---|---|---|---|---|
| AutoClass | 89.346 (89.035-89.725) | 2.000 | 5 | 88.271 (88.055-88.430) | 25.965 | 5 | +1.075 | 13x |
| AutoClass (n_jobs=16) | 89.346 (89.035-89.725) | 0.798 | 5 | 88.271 (88.055-88.430) | 25.965 | 5 | +1.075 | 33x |
| HoeffdingTree | 85.925 | 0.005 | 1 | 85.615 | 0.078 | 1 | +0.310 | 15x |
| HoeffdingAdaptiveTree | 87.350 | 0.023 | 1 | 87.075 | 0.143 | 1 | +0.275 | 6x |
| KNN | 85.470 | 0.551 | 1 | 85.470 | 1.334 | 1 | +0.000 | 2x |
| NaiveBayes | 77.265 | 0.004 | 1 | 77.235 | 0.061 | 1 | +0.030 | 15x |

## exp1b (electricity, 20000 instances)

| method | fugaxml acc | rs time (s) | rs runs | CapyMOA acc | CapyMOA time (s) | CapyMOA runs | diff (pp) | speed-up |
|---|---|---|---|---|---|---|---|---|
| AutoClass | 89.346 (89.035-89.725) | 1.991 | 5 | 88.379 (88.190-88.655) | 10.045 | 5 | +0.967 | 5x |
| AutoClass (n_jobs=16) | 89.346 (89.035-89.725) | 0.768 | 5 | 88.379 (88.190-88.655) | 10.045 | 5 | +0.967 | 13x |

## exp2 (electricity, 20000 instances)

| method | fugaxml acc | rs time (s) | rs runs | CapyMOA acc | CapyMOA time (s) | CapyMOA runs | diff (pp) | speed-up |
|---|---|---|---|---|---|---|---|---|
| SuccessiveHalving | 88.245 | 0.015 | 1 | 87.225 | 99.113 | 1 | +1.020 | 6478x |
| SuccessiveHalving (n_jobs=16) | 88.245 | 0.013 | 1 | 87.225 | 99.113 | 1 | +1.020 | 7866x |
| Bandit | 87.323 (86.995-87.635) | 0.016 | 5 | 85.428 (84.255-86.405) | 57.762 | 5 | +1.895 | 3722x |
| HoeffdingTree | 85.925 | 0.005 | 1 | 85.615 | 0.085 | 1 | +0.310 | 16x |
| Bandit_burnin2 | 85.563 (84.615-86.550) | 0.011 | 5 | - | - | 0 | - | - |

## exp3 (electricity, 8000 instances)

| method | fugaxml acc | rs time (s) | rs runs | CapyMOA acc | CapyMOA time (s) | CapyMOA runs | diff (pp) | speed-up |
|---|---|---|---|---|---|---|---|---|
| AutoClass | 91.502 (91.412-91.675) | 6.002 | 5 | 91.535 (91.275-91.662) | 73.877 | 5 | -0.032 | 12x |
| AutoClass (n_jobs=16) | 91.502 (91.412-91.675) | 2.527 | 5 | 91.535 (91.275-91.662) | 73.877 | 5 | -0.032 | 29x |
| SuccessiveHalving | 91.725 | 0.967 | 1 | 91.300 | 57.720 | 1 | +0.425 | 60x |
| SuccessiveHalving (n_jobs=16) | 91.725 | 0.496 | 1 | 91.300 | 57.720 | 1 | +0.425 | 116x |
| Bandit | 90.290 (89.950-90.525) | 0.555 | 5 | 89.847 (89.475-90.250) | 29.747 | 5 | +0.443 | 54x |
| HoeffdingTree | 86.612 | 0.002 | 1 | 86.463 | 0.047 | 1 | +0.150 | 22x |
| KNN | 84.775 | 0.215 | 1 | 84.775 | 0.504 | 1 | +0.000 | 2x |
| AdaptiveRandomForest | 91.375 | 0.547 | 1 | 90.112 | 10.043 | 1 | +1.263 | 18x |
| HoeffdingAdaptiveTree | 88.050 | 0.009 | 1 | 87.525 | 0.045 | 1 | +0.525 | 5x |
| LeveragingBagging | 90.388 | 0.949 | 1 | 90.188 | 4.001 | 1 | +0.200 | 4x |
| StreamingRandomPatches | 91.763 | 0.552 | 1 | 91.325 | 10.462 | 1 | +0.438 | 19x |
| SuccessiveHalving_baseseeds | 91.455 (91.388-91.525) | 0.835 | 5 | 91.500 (91.362-91.638) | 58.363 | 5 | -0.045 | 70x |

## exp4 (sea_drift, 8000 instances)

| method | fugaxml acc | rs time (s) | rs runs | CapyMOA acc | CapyMOA time (s) | CapyMOA runs | diff (pp) | speed-up |
|---|---|---|---|---|---|---|---|---|
| AutoClass | 86.953 (86.875-87.000) | 4.897 | 5 | 87.007 (86.912-87.050) | 24.504 | 5 | -0.055 | 5x |
| AutoClass (n_jobs=16) | 86.953 (86.875-87.000) | 2.093 | 5 | 87.007 (86.912-87.050) | 24.504 | 5 | -0.055 | 12x |
| SuccessiveHalving | 86.250 | 0.490 | 1 | 86.775 | 54.501 | 1 | -0.525 | 111x |
| SuccessiveHalving (n_jobs=16) | 86.250 | 0.293 | 1 | 86.775 | 54.501 | 1 | -0.525 | 186x |
| Bandit | 85.418 (85.138-85.713) | 0.197 | 5 | 84.707 (83.800-85.325) | 22.395 | 5 | +0.710 | 114x |
| HoeffdingTree | 85.213 | 0.001 | 1 | 85.088 | 0.023 | 1 | +0.125 | 17x |
| KNN | 84.362 | 0.144 | 1 | 84.362 | 0.330 | 1 | +0.000 | 2x |
| AdaptiveRandomForest | 86.763 | 0.489 | 1 | 86.912 | 3.917 | 1 | -0.150 | 8x |
| HoeffdingAdaptiveTree | 84.975 | 0.004 | 1 | 84.800 | 0.031 | 1 | +0.175 | 7x |
| LeveragingBagging | 86.575 | 0.369 | 1 | 86.375 | 1.535 | 1 | +0.200 | 4x |
| StreamingRandomPatches | 86.638 | 0.443 | 1 | 86.638 | 4.160 | 1 | +0.000 | 9x |
| SuccessiveHalving_baseseeds | 86.233 (85.463-86.625) | 0.450 | 5 | 86.668 (86.300-86.800) | 58.416 | 5 | -0.435 | 130x |

## exp5 (agrawal_drift, 40000 instances)

| method | fugaxml acc | rs time (s) | rs runs | CapyMOA acc | CapyMOA time (s) | CapyMOA runs | diff (pp) | speed-up |
|---|---|---|---|---|---|---|---|---|
| AutoClass | 89.159 (88.157-91.030) | 3.834 | 5 | 85.372 (85.203-85.677) | 53.352 | 3 | +3.787 | 14x |
| AutoClass (n_jobs=16) | 89.159 (88.157-91.030) | 1.550 | 5 | 85.372 (85.203-85.677) | 53.352 | 3 | +3.787 | 34x |
| HoeffdingTree | 78.935 | 0.013 | 1 | 78.823 | 0.193 | 1 | +0.112 | 15x |
| HoeffdingAdaptiveTree | 90.487 | 0.044 | 1 | 78.237 | 0.250 | 1 | +12.250 | 6x |
| KNN | 67.140 | 1.112 | 1 | 67.140 | 4.083 | 1 | +0.000 | 4x |
| NaiveBayes | 60.295 | 0.010 | 1 | 60.290 | 0.148 | 1 | +0.005 | 15x |

