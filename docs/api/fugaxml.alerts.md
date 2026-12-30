# `fugaxml.alerts`

From anomaly scores to alerts.

## `AdaptiveThreshold`

```python
AdaptiveThreshold(k: float = 3.0, window_size: int | None = 1000, grace_period: int = 100)
```

An alert when the score is more than `k` standard deviations above
the mean of the last `window_size` scores (None: of all of them), once
`grace_period` scores have been seen.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `Alert`

```python
Alert(score: ForwardRef('float'), value: ForwardRef('float'), alert: ForwardRef('bool | None'))
```

What a pipeline says of one instance.

## `AlertCooldown`

```python
AlertCooldown(period: int)
```

After a threshold: once an alert has gone out, none for the next `period` instances.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `AnomalyEnsemble`

```python
AnomalyEnsemble(members, combine: str = 'mean')
```

Several detectors as one: the mean, the maximum or the median of
their scores. Scores of different detectors are on different scales, so
give each member its calibrator:

    ensemble = AnomalyEnsemble([
        HalfSpaceTrees(schema) | ConformalScoreCalibrator(),
        RobustRandomCutForest(schema) | ConformalScoreCalibrator(),
    ], combine="max")
    model = ensemble | StaticThreshold(0.99)

Note that the mean or the maximum of calibrated values is no longer
calibrated itself: put a calibrator after the ensemble for that.

| Method | What it does |
|---|---|
| `predict(instance) -> int` | 1 if the combined score of the instance is above 0.5, otherwise 0. |
| `score_instance(instance) -> float` | The scores of the members for the instance, combined (mean, maximum or median); changes nothing. |
| `score_then_train(instance) -> float` | Each member scores the instance and then learns from it; returns the scores combined. |
| `train(instance) -> None` | Train every member on the instance. |

## `AnomalyLikelihood`

```python
AnomalyLikelihood(learning_period: int = 288, estimation_samples: int = 100, window_size: int = 8640, reestimation_period: int = 100, short_window_size: int = 10)
```

The anomaly likelihood of Numenta (Ahmad et al., 2017): how unusual
the mean of the last `short_window_size` scores is under a normal
distribution of such means, estimated over the last `window_size` scores
every `reestimation_period` of them. It is 0.5 for the first
`learning_period + estimation_samples` scores. An unusually low mean
counts too, and after a score above 0.99999 the next ones are held at
0.999 while the run lasts, as in NuPIC.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `AnomalyPipeline`

```python
AnomalyPipeline(*steps)
```

Transforms, a detector and stages, in that order; made with `|`.

`update(instance)` is the call for a stream: it scores the instance,
then everything learns from it, and it returns an `Alert`. The pipeline
is also a detector (`score_instance`, `train`, `predict`,
`score_then_train`), with the value after its last calibrator as the
score, so it can be evaluated or put in an `AnomalyEnsemble`.

Without a detector (`ConformalScoreCalibrator() | StaticThreshold(0.99)`)
it takes scores in place of instances.

| Method | What it does |
|---|---|
| `predict(instance) -> int` | 1 if `instance` would be an alert now, else 0; changes nothing. Without a threshold: whether the value is above 0.5. |
| `score_instance(instance) -> float` | The value `update` would give for `instance`; changes nothing. |
| `score_then_train(instance) -> float` | `update(instance)`, returning only its value: the score after the calibrators (the raw score if there is none). |
| `train(instance) -> None` | `update(instance)` without returning the alert: the pipeline scores the instance and learns from it. |
| `update(instance) -> Alert` | Scores `instance` (a score, in a pipeline without a detector), learns from it, and says whether it is an alert. |
| `update_many(X) -> tuple[np.ndarray, np.ndarray, np.ndarray \| None]` | `update` for each row of `X` (each score, without a detector): the scores, the values and the alerts as arrays. |

## `ConformalScoreCalibrator`

```python
ConformalScoreCalibrator(window_size: int = 1000)
```

One minus the conformal p-value of the score among the last
`window_size` scores: the number of them below it, over their number
plus one (Laxhammar and Falkman, 2013). If the scores are exchangeable,
the output is at least `1 - a` for at most a share `a` of them, whatever
their distribution: `StaticThreshold(0.99)` after it alerts on at most
1 % of normal data.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `ConsecutiveAnomalies`

```python
ConsecutiveAnomalies(count: int)
```

After a threshold: an alert only once `count` alerts in a row have come in.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `DriftAdaptiveDetector`

```python
DriftAdaptiveDetector(schema, detector, drift_detector=None, warm_up: int = 1000, random_seed: int = 1)
```

A detector that is replaced when its scores change.

    detector = DriftAdaptiveDetector(schema, HalfSpaceTrees, warm_up=1000)

`detector` is a class or a function that takes the schema and returns a
detector (`functools.partial` to set parameters). A drift detector
(`drift_detector`, ADWIN by default) reads the scores; when it reports a
change, a new detector starts learning beside the current one, which
keeps scoring for `warm_up` instances more, and then the new one takes
its place. `drifts` counts the replacements. The first `warm_up` scores
of the stream are not read: a detector that is starting changes its
scores by itself.

This scheme is FugaxML's own. A change in the scores is not always a
change in the data: a long incident moves them too, and the detector is
then replaced by one that has seen the incident as normal.

| Method | What it does |
|---|---|
| `predict(instance) -> int` | The `predict` of the current detector for the instance. |
| `score_instance(instance) -> float` | The score of the current detector for the instance; changes nothing. |
| `score_then_train(instance) -> float` | The current detector scores the instance and learns from it; returns the score. The score is also given to the drift detector (after the first `warm_up` instances, if it is finite), and a detector that is waiting to replace the current one learns from the instance too. |
| `train(instance) -> None` | The same as `score_then_train`, without returning the score. |

## `DynamicThreshold`

```python
DynamicThreshold(window_size: int = 2100, span: float = 105.0, p: float = 0.13)
```

The nonparametric dynamic threshold of Hundman et al. (2018), one
score at a time. The scores are smoothed with an exponential average of
span `span`; over the last `window_size` smoothed scores, the threshold
is the `mean + z std` (z from 2.5 to 10) that lowers the mean and the
deviation of what stays below it most, per anomaly it makes; and an
alert stands only if its run is clearly above the rest (a drop of more
than `p` in the sorted maxima). Scores must not be negative (a negative
one counts as 0). It is made for errors of a forecast; on a probability
from a calibrator it has little to work with.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `GaussianTailCalibrator`

```python
GaussianTailCalibrator(window_size: int | None = None, short_window_size: int = 1)
```

The normal CDF of the score, standardised with the mean and the
deviation of the last `window_size` scores (None: of all of them). It
assumes the scores are about normal. With `short_window_size` above 1
the mean of that many last scores is standardised in place of the score,
as in Ahmad et al. (2017), which makes the output smoother and no longer
the probability of one score.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `Hysteresis`

```python
Hysteresis(high: float, low: float)
```

An alert that starts when the score reaches `high` and lasts until it
falls below `low`, so a score that hovers around one threshold does not
switch the alert on and off.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `QuantileThreshold`

```python
QuantileThreshold(q: float, window_size: int = 1000)
```

An alert when the score is above the quantile `q` of the last
`window_size` scores. The quantile is the conformal one (the value of
rank `ceil(q (n + 1))` among `n`), so on exchangeable scores at most a
share `1 - q` alert; there is no alert while the window is too short to
have that rank (199 scores for `q=0.995`).

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `RollingQuantileCalibrator`

```python
RollingQuantileCalibrator(window_size: int = 1000)
```

The level of the score in the last `window_size` scores: the share
of them below it, with ties counted by half. Unlike
`ConformalScoreCalibrator` it reaches 1 for a score above all of the
window, and a run of equal scores gives 0.5, not 0.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `SPOTProbabilityCalibrator`

```python
SPOTProbabilityCalibrator(q: float = 0.0001, num_init: int = 1000, level: float = 0.98, depth: int = 0, max_peaks: int = 1000)
```

One minus the probability of a score this high, from a generalised
Pareto tail fitted to the scores above the quantile `level` of the first
`num_init` (SPOT, Siffer et al., 2017). The output is 0 for a score that
is not in the tail and passes `1 - q` exactly when the score passes the
threshold of SPOT for the risk `q`, which `threshold` gives. With
`depth` above 0 the mean of the last `depth` normal scores is taken off
first (DSPOT), for scores that drift. At most `max_peaks` scores of the
tail are kept. Scores above the threshold are not learned.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `StaticThreshold`

```python
StaticThreshold(threshold: float)
```

An alert when the score is at least `threshold`.

| Method | What it does |
|---|---|
| `learn(score: float) -> None` | Learns `score` without answering for it. |
| `transform(score: float) -> float` | The answer for `score`; changes nothing. |
| `update(score: float) -> float` | The answer for `score` from the scores before it, then learning it. |
| `update_many(scores) -> np.ndarray` | `update` for each score of an array, in order. |

## `incident_metrics`

```python
incident_metrics(alerts, labels, early: int = 0, late: int = 0) -> dict
```

What a run of alerts did against the incidents of a labelled stream.

An incident is a run of consecutive positive labels. It is detected when
an alert falls inside it, or up to `early` instances before its start or
`late` after its end. A false alarm is a run of consecutive alerts that
touches no incident.

Returns a dict with `incidents`, `detected`, `incident_recall`,
`delays` (for each detected incident, the first alert minus its start,
in instances), `mean_delay`, `median_delay`, `alert_instances`,
`alert_episodes`, `false_alarm_episodes`, `false_alarm_instances`,
`episode_precision` (the share of runs of alerts that touch an incident)
and `false_alarms_per_1000` (false alarm episodes per 1,000 instances).
A ratio without a denominator is None.

The recall is the existence reward of Tatbul et al. (2018) and the
criterion of the point-adjust protocol (Xu et al., 2018), without the
rewriting of the labels that inflates point-adjusted F1; none of these
numbers is comparable with a published point-adjusted F1 or NAB score.
