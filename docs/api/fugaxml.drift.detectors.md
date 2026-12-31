# `fugaxml.drift.detectors`

Drift detectors with CapyMOA's interface.

## `ADWIN`

```python
ADWIN(delta: float = 0.002)
```

ADWIN change detector (`capymoa.drift.detectors.ADWIN` interface).

Feed values with `add_element`; `detected_change()` tells whether the
last value triggered a detection. As in CapyMOA/MOA, only **increases**
of the mean are reported (use `fugaxml.Adwin` to get changes in both
directions). `detection_index` lists the positions
(1-based count of elements seen) of all detections.

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction). A change is reported when the window shrinks and its mean went up, as in MOA; its position is then added to `detection_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | ADWIN has no warning zone: always False. |
| `get_params() -> dict` | The parameter of the detector: `{"delta": ...}`. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `CUSUM`

```python
CUSUM(min_n_instances: int = 30, delta: float = 0.005, lambda_: float = 50)
```

CUSUM (`capymoa.drift.detectors.CUSUM`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `DDM`

```python
DDM(min_n_instances: int = 30, warning_level: float = 2.0, out_control_level: float = 3.0)
```

Drift Detection Method (`capymoa.drift.detectors.DDM`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `EDDM`

```python
EDDM()
```

Early Drift Detection Method (`capymoa.drift.detectors.EDDM`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `EWMAChart`

```python
EWMAChart(min_n_instances: int = 30, lambda_: float = 0.2)
```

EWMA chart (`capymoa.drift.detectors.EWMAChart`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `GeometricMovingAverage`

```python
GeometricMovingAverage(min_n_instances: int = 30, lambda_: float = 1.0, alpha: float = 0.99)
```

Geometric moving average chart (`capymoa.drift.detectors.GeometricMovingAverage`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `HDDMAverage`

```python
HDDMAverage(drift_confidence: float = 0.001, warning_confidence: float = 0.005, test_type: str = 'Two-sided', CLI: str | None = None)
```

HDDM-A (`capymoa.drift.detectors.HDDMAverage`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `HDDMWeighted`

```python
HDDMWeighted(drift_confidence: float = 0.001, warning_confidence: float = 0.005, lambda_: float = 0.05, test_type: str = 'Two-sided', CLI: str | None = None)
```

HDDM-W (`capymoa.drift.detectors.HDDMWeighted`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `OPTWIN`

```python
OPTWIN(rigor: float = 0.5, drift_confidence: float = 0.999, warning_confidence: float = 0.9, empty_w: bool = True, w_length_max: int = 1000, w_length_min: int = 30, minimum_noise: float = 1e-06)
```

OPTWIN, optimal sub-window drift detector (`capymoa.drift.detectors.OPTWIN`).

Port of CapyMOA's Python implementation. Two differences, both
documented in `docs/DECISIONS.md`:

* When its window is full (`w_length_max` values without a drift)
  CapyMOA's running sums stop describing the window, because its
  circular list overwrites the oldest value before reading it. Here the
  sums are kept right.
* The optimal cuts are the largest root of the test equation. CapyMOA's
  `fsolve` finds the same root when `w_length_min >= 30`; below that it
  can return a different cut.

`empty_w=False` is not supported (CapyMOA accepts it and ignores it).
`drift_type` lists, as in CapyMOA, the test ("t" or "f") behind every
warning and drift.

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value and update the change and warning flags. Each warning and each change recorded adds to `drift_type` the test that raised it (a warning is always from the t-test, "t"). |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters of the detector: rigor, drift and warning confidence, and the window length limits. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. `drift_type` is emptied. |

## `PageHinkley`

```python
PageHinkley(min_n_instances: int = 30, delta: float = 0.005, lambda_: float = 50.0, alpha: float = 0.9999)
```

Page-Hinkley test (`capymoa.drift.detectors.PageHinkley`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `RDDM`

```python
RDDM(min_n_instances: int = 129, warning_level: float = 1.773, drift_level: float = 2.258, max_size_concept: int = 40000, min_size_concept: int = 7000, warning_limit: int = 1400)
```

Reactive Drift Detection Method (`capymoa.drift.detectors.RDDM`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `SEED`

```python
SEED(delta: float = 0.05, block_size: int = 32, epsilon_prime: float = 0.01, alpha: float = 0.8, compress_term: int = 75)
```

SEED (`capymoa.drift.detectors.SEED`): ADWIN-like test on block
boundaries with compression of homogeneous blocks. No warning zone.

MOA only accepts `block_size` in 32..256, `epsilon_prime` in
0.0025..0.01, `alpha` in 0.2..0.8 and `compress_term` in 50..100; wider
values work here but have no MOA counterpart to compare with.

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `STEPD`

```python
STEPD(window_size: int = 30, alpha_drift: float = 0.003, alpha_warning: float = 0.05)
```

STEPD (`capymoa.drift.detectors.STEPD`).

| Method | What it does |
|---|---|
| `add_element(element: float) -> None` | Add one value (for example 0/1 for a right/wrong prediction) and update the change and warning flags; the position of a change goes to `detection_index` and that of a warning to `warning_index`. |
| `detected_change() -> bool` | True if the last element added signalled a change. |
| `detected_warning() -> bool` | True if the detector is in its warning zone after the last element added. |
| `get_params() -> dict` | The parameters given at construction, as a dict. |
| `reset(clean_history: bool = False) -> None` | Forget the detector's state. The history (`data`, `detection_index`, `warning_index` and the count `idx`) is kept unless `clean_history` is True. |

## `STUDD`

```python
STUDD(student, min_n_instances: int = 500, detector=None)
```

STUDD, student-teacher unsupervised drift detection
(`capymoa.drift.detectors.STUDD`; port of CapyMOA's Python class).

A student classifier learns to reproduce the predictions of the model
being monitored (the teacher); a drift detector (ADWIN by default)
watches the stream of agreements (1 = the student predicted what the
teacher did). No true labels are needed.

`student` is any classifier of `fugaxml.classifier`; `detector` any
detector of this module fed with one number per element.

| Method | What it does |
|---|---|
| `add_element(instance_x, teacher_prediction) -> None` | `instance_x`: an instance or a feature vector; `teacher_prediction`: the class index predicted by the monitored model (None = it abstained: the element is ignored). |
| `detected_change() -> bool` | True if the inner detector signalled a change at the last element monitored. |
| `detected_warning() -> bool` | True if the inner detector is in its warning zone. |
| `get_params() -> dict` | `str()` of the student and of the inner detector, and `min_n_instances`. |
| `instance_from_arr(x, y)` | A labelled instance of the student's schema with the teacher's prediction as its label. |
| `reset(clean_history: bool = False) -> None` | Resets the detector (not the student, as in CapyMOA). |

## Names documented in their own module

[`AndersonDarling`](fugaxml.drift.data_drift.md#andersondarling), [`BNDM`](fugaxml.drift.data_drift.md#bndm), [`BaseDataDriftDetector`](fugaxml.drift.data_drift.md#basedatadriftdetector), [`ChiSquare`](fugaxml.drift.data_drift.md#chisquare), [`CramerVonMises`](fugaxml.drift.data_drift.md#cramervonmises), [`D3`](fugaxml.drift.data_drift.md#d3), [`DataDriftResult`](fugaxml.drift.data_drift.md#datadriftresult), [`EnergyDistance`](fugaxml.drift.data_drift.md#energydistance), [`Hellinger`](fugaxml.drift.data_drift.md#hellinger), [`JensenShannon`](fugaxml.drift.data_drift.md#jensenshannon), [`KLDivergence`](fugaxml.drift.data_drift.md#kldivergence), [`KolmogorovSmirnov`](fugaxml.drift.data_drift.md#kolmogorovsmirnov), [`MMD`](fugaxml.drift.data_drift.md#mmd), [`PSI`](fugaxml.drift.data_drift.md#psi), [`Wasserstein`](fugaxml.drift.data_drift.md#wasserstein)
