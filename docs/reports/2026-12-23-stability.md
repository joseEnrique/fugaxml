# Stability: six checks before 0.7.1

Date: 2026-12-23. Scripts in `docs/reports/stability/` (`infinite.py`,
`compat.py`, `memory.py`); tests in `python/tests/test_stability.py`,
`test_observability.py` and `test_recoverable_session.py`.

Six things were checked on the code of 0.7.0. Four found errors, fixed
here; two found none and are now run by CI.

| Check | Result |
|---|---|
| Infinite values in classifiers and regressors | Error: they were computed with. Fixed |
| `anomaly_threshold` of `HalfSpaceTrees` | Error: any finite number was taken. Fixed |
| Errors raised by the monitoring callback | Error: the observation in hand was lost. Fixed |
| Checkpoints | Models of 0.6.0 read the same. Error in sessions: a learner for other data was accepted. Fixed |
| Clean installation | No error found. Now a step of CI |
| Memory over a long run | No growth found. One learner is large |

## 1. Infinite values

`python docs/reports/stability/infinite.py`: every classifier and
regressor sees 200 instances, then 20 with one infinite feature, then 80
clean ones; quality on those 80 (accuracy for classifiers, mean absolute
error for regressors) against a copy that saw no infinite value.

In 0.7.0 all 38 learners computed with the infinite values. Those whose
quality moved by more than a tenth:

| Learner | Clean stream | 0.7.0, after the infinite values | Now (the 20 are refused) |
|---|---:|---:|---:|
| `SGDClassifier` | 0.725 | 0.500 | 0.775 |
| `PassiveAggressiveClassifier` | 0.738 | 0.500 | 0.787 |
| `KNN` | 0.900 | 0.675 | 0.863 |
| `CSMOTE` | 0.963 | 0.863 | 0.863 |
| `KNNRegressor` | 0.659 | 1.956 | 0.729 |
| `SGDRegressor` | 0.900 | NaN | 0.941 |
| `PassiveAggressiveRegressor` | 0.274 | NaN | 0.272 |
| `FIMTDD` | 1.196 | 1.460 | 1.240 |
| `ORTO` | 1.196 | 1.460 | 1.240 |
| `StreamingGradientBoostedRegression` | 0.471 | 0.631 | 0.439 |
| `AdaptiveInterval` | 1.196 | 1.460 | 1.240 |

`SGDRegressor` and `PassiveAggressiveRegressor` answered NaN from then on,
for good; the two linear classifiers stayed at chance.

Now `Schema::validate_features` in the Rust core, which every call with
features goes through, returns an error for an infinite value: a
`ValueError` naming the row and the feature, before the model is touched.
All 38 learners and the four multi-label wrappers refuse it in `predict`,
in `train`, in blocks and in the array calls, and their pickled state is
the same before and after (88 tests). NaN is still a missing value.

Of the anomaly detectors, eight already refused it. `HalfSpaceTrees` takes
it: it only compares values with its cuts, and an infinite value goes to
the outermost region as any value beyond the expected range does. The
transforms (`Imputer`, `StandardScaler`, `OneHotEncoder`,
`EntityFeatures`) gave finite output again after one; they were left as
they are.

**Cost.** Main against this branch, two wheels in two clean environments,
three alternating rounds, best of 7; 200,000 rows of 20 features
(`rbf20`), one thread, the 16-core virtual machine:

| Call | Main | Now | |
|---|---:|---:|---:|
| `NaiveBayes.prequential` | 107.2 ms | 107.6 ms | +0.4 % |
| `HoeffdingTree.prequential` | 152.3 ms | 153.9 ms | +1.1 % |
| `HoeffdingTree.predict` | 82.3 ms | 84.5 ms | +2.8 % |
| `HoeffdingTree.learn` | 139.4 ms | 140.3 ms | +0.6 % |
| `HoeffdingTree`, one by one (20,000) | 27.0 ms | 27.6 ms | +2.2 % |

The scan alone is 1.2 to 1.4 ms for the 4,000,000 values (measured with
`MajorityClass`, which does nothing else). A first version, with the scan
written inside `validate_features`, cost 4 to 9 % on these calls, far more
than the scan: the code around it had moved. It is now a function of its
own, kept out of line. These are the fastest models; on an ensemble the
difference cannot be seen.

## 2. `anomaly_threshold` of `HalfSpaceTrees`

The score is `0.5 - mass / max_mass + anomaly_threshold`. Any finite
threshold was accepted: with 7 the scores were 7.5, with -3 they were
-2.5, and `predict` (score over 0.5) meant nothing. MOA gives the option
the range up to 1 (read from `HSTrees().anomalyThresholdOption` of the
MOA in CapyMOA 0.15.1: minimum 5e-324, maximum 1.0), and refuses 7. Now a
value outside 0 to 1, NaN included, raises `ValueError`. A model saved
with such a threshold still loads.

## 3. Errors raised by the monitoring callback

`on_metric` is called in the middle of `predict` and `label`. When it
raised:

- in `predict`, after the learner had answered: the observation was never
  remembered, so its label was later an unknown one;
- in `label`, after the observation had left the queue: it was never
  scored nor learned.

Now an error of the callback is counted in `session.metric_errors` and
the first one of a session is shown as a `RuntimeWarning`; the session
goes on. The test drives two sessions through 600 readings with late,
missing and repeated labels, one with a callback that always raises, and
through a checkpoint: counters, accuracy and the learner's probabilities
are the same.

## 4. Checkpoints

**Models of 0.6.0.** `compat.py write` with fugaxml 0.6.0 installed from
PyPI trains the 50 learners of that version (classifiers, regressors,
multi-label wrappers, anomaly detectors) on 200 instances and pickles
them; `compat.py check` with this code loads them and repeats the next
100 instances: 50 of 50 give the same answers to the last bit. CI now
does this on every pull request.

**Damaged files.** A native model with one bit flipped (300 trials each
on a `HoeffdingTree` of 800 bytes and a forest of 361 kB), cut short,
with another format number or with bytes added is refused with an error
that says which (the file has a checksum): 600 of 600, no crash.

**Sessions.** Two errors in `DelayedLabels.from_checkpoint`, fixed:

- a learner built for other data (a regressor in a classification
  session, or another number of features or classes) was accepted, and
  the session failed at the first label; it is now refused with both
  descriptions in the message. A learner of your own without a schema is
  taken as it is;
- a file cut short raised pickle's own error, and one without a format
  number a `KeyError`; both are now a `ValueError` naming the file.

## 5. Clean installation

The wheel alone, in a new environment, used from outside the source
tree: every module of the package imported, then
`python/tests/smoke_wheel.py`.

| Python | NumPy | Result |
|---|---|---|
| 3.9.25 | 1.22.4 (the oldest declared) | every module imports; smoke passes |
| 3.9.25 | 2.0.2 | the same |
| 3.13.18 | 2.5.5 | the same |
| 3.14.10 | 2.5.5 | the same |

No error found. `smoke_wheel.py` now imports every module, and CI
installs the wheel with Python 3.9 and NumPy 1.22 and with Python 3.12
and the newest NumPy. Linux x86_64 only here; the other platforms are
those of the release workflow.

## 6. Memory over a long run

`python docs/reports/stability/memory.py`: 2,000,000 instances for each
case, made as they go, a change of concept every 250,000; resident memory
of the process every tenth. Core i7-6700K, Python 3.12.13, NumPy 2.5.5.
The sessions have labels 500 instances late, one in seven missing, one in
thirty twice, and one reading in fifty repeated.

| Case | MB at 10 % | at 50 % | at 100 % | Second half | Component, MB |
|---|---:|---:|---:|---:|---:|
| NaiveBayes | 39.0 | 39.0 | 39.0 | +0.0 | 0.00 |
| HoeffdingTree | 39.3 | 40.1 | 40.7 | +0.7 | 1.67 |
| HoeffdingAdaptiveTree | 39.3 | 39.5 | 39.5 | +0.0 | 0.25 |
| AdaptiveRandomForestClassifier (30) | 48.2 | 51.8 | 52.2 | +0.4 | 10.79 |
| KNN | 39.4 | 39.4 | 39.4 | +0.0 | 0.05 |
| SGDClassifier | 39.1 | 39.1 | 39.1 | +0.0 | 0.00 |
| FIMTDD | 59.8 | 62.7 | 63.8 | +1.1 | 23.74 |
| AdaptiveRandomForestRegressor (30) | 634.8 | 800.0 | 800.8 | +0.7 | 654.55 |
| HalfSpaceTrees | 58.9 | 58.9 | 58.9 | +0.0 | not reported |
| RobustRandomCutForest | 66.1 | 66.1 | 66.1 | +0.0 | not reported |
| StreamingIsolationForest | 43.6 | 43.6 | 43.6 | +0.0 | not reported |
| session: DelayedLabels + NaiveBayes | 41.6 | 41.5 | 41.4 | -0.1 | 0.10 |
| session: DelayedLabels + pipeline (EntityFeatures, 5,000 machines over a limit of 1,000) + HoeffdingTree, with a callback | 43.8 | 45.2 | 46.0 | +0.8 | 0.10 |

"Component" is what the model reports (`model_bytes`), or for a session
the attribute values of its waiting observations.

No case grows without end: the largest growth over the last million
instances is 1.1 MB. The interpreter with NumPy and the package is 39 MB.

`AdaptiveRandomForestRegressor` with 30 trees reaches 800 MB within the
first million instances and stays there. It is bounded, and it is large:
60 times the classifier forest of the same size on the same data. Its
cause was not looked into here.

## Tests

- `cargo test --release -p fugaxml`: 227 passed.
- `pytest python/tests -q`: 702 passed, 21 skipped (models to download,
  `tabicl`, a Kafka broker), before the last change to the scan; the
  tests of the files touched were run again after it (122 passed).

## Limits

- The clean installation was tried on Linux x86_64.
- The models of 0.6.0 are compared through pickle, on one small stream
  each; sessions could not be compared, as 0.6.0 had no checkpoints of
  sessions.
- The memory run is one stream of six features; the trees are bounded by
  their own limits, which another stream may reach later.
- `HalfSpaceTrees` still takes infinite values.
