# From anomaly scores to alerts

A detector gives every instance a score. To page someone you need more
than that: a score that means the same whatever the detector, a rule that
says when it is an alert, and a way to count how the alerts did against
the incidents that really happened. This page builds that, step by step,
with `fugaxml.alerts`.

## A stream with incidents

Four sensors that move together, and five incidents of 30 readings in
which two of the sensors go off. The labels are only used at the end, to
measure.

```python
import numpy as np

from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
n = 10_000
X = rng.normal(size=(n, 4)) + np.sin(np.arange(n) / 80)[:, None]
is_incident = np.zeros(n, dtype=int)
for start in (3_000, 4_500, 6_000, 7_500, 9_000):
    X[start:start + 30, :2] += 4
    is_incident[start:start + 30] = 1

stream = NumpyStream(X, is_incident, target_name="incident")
schema = stream.get_schema()
print(f"{n} readings, {is_incident.sum()} of them inside 5 incidents")
```

<!-- output -->
```text
10000 readings, 150 of them inside 5 incidents
```

## The problem: every detector has its own scale

```python
from fugaxml.anomaly import Loda, RobustRandomCutForest

for detector in (RobustRandomCutForest(schema), Loda(schema)):
    scores = np.array([detector.score_then_train(instance) for instance in stream])
    stream.restart()
    print(f"{str(detector):22} median {np.median(scores):6.2f}   99th percentile {np.quantile(scores, 0.99):6.2f}")
```

<!-- output -->
```text
RobustRandomCutForest  median   5.73   99th percentile  71.55
Loda                   median   1.73   99th percentile   3.04
```

A threshold of 10 would mean one thing for the first and nothing for the
second.

## Step 1: calibrate the score

A calibrator reads the scores and gives back a number between 0 and 1,
higher for stranger. `ConformalScoreCalibrator` gives the rank of the
score among the last `window_size` scores, so its output means the same
for any detector: a value of 0.99 or more comes up for at most 1 % of
normal readings.

```python
from fugaxml.alerts import ConformalScoreCalibrator

for detector in (RobustRandomCutForest(schema), Loda(schema)):
    calibrator = ConformalScoreCalibrator(window_size=1000)
    values = np.array([calibrator.update(detector.score_then_train(instance)) for instance in stream])
    stream.restart()
    quiet = values[2000:][is_incident[2000:] == 0]
    print(f"{str(detector):22} share of quiet readings at 0.99 or more: {100 * (quiet >= 0.99).mean():.1f} %")
```

<!-- output -->
```text
RobustRandomCutForest  share of quiet readings at 0.99 or more: 0.8 %
Loda                   share of quiet readings at 0.99 or more: 0.7 %
```

`update` answers for a score from the scores that came before it and
learns it afterwards. `transform` answers without learning.

The other calibrators make an assumption in exchange for something:
`GaussianTailCalibrator` (the scores are about normal) and
`SPOTProbabilityCalibrator` (the highest scores follow a Pareto tail) can
tell a score far above everything seen from one just above it, which a
rank cannot; `AnomalyLikelihood` looks at a short average of the scores,
so it reacts to a change that lasts.

## Step 2: a pipeline with `|`

Transforms, the detector, a calibrator and a threshold, joined with `|`,
are one model. `update` scores the instance, lets every part learn from
it, and returns the score, the calibrated value and whether it is an
alert.

```python
from fugaxml.alerts import StaticThreshold, incident_metrics
from fugaxml.preprocessing import StandardScaler

model = (
    StandardScaler(schema)
    | RobustRandomCutForest(schema)
    | ConformalScoreCalibrator(window_size=1000)
    | StaticThreshold(0.99)
)
print(model)

results = [model.update(instance) for instance in stream]
stream.restart()
print(results[3_000])   # the first reading of the first incident
alerts = np.array([r.alert for r in results])
print(f"{alerts.sum()} readings with an alert")
```

<!-- output -->
```text
StandardScaler | RobustRandomCutForest | ConformalScoreCalibrator | StaticThreshold
Alert(score=106.85857863671363, value=0.993006993006993, alert=True)
114 readings with an alert
```

## Step 3: count by incident, not by reading

Nobody reads 10,000 verdicts. What matters is how many incidents had an
alert, how late, and how many times the alert went off for nothing.

```python
def report(alerts):
    m = incident_metrics(alerts, is_incident)
    print(f"incidents detected: {m['detected']} of {m['incidents']}   median delay: {m['median_delay']:.0f} readings   "
          f"false alarms: {m['false_alarm_episodes']} ({m['false_alarms_per_1000']:.1f} per 1,000 readings)")

report(alerts)
```

<!-- output -->
```text
incidents detected: 5 of 5   median delay: 0 readings   false alarms: 84 (8.4 per 1,000 readings)
```

Every incident is found at once, with a false alarm every hundred
readings or so: about the 1 % the threshold allows.

## Step 4: rules that make alerts usable

A single strange reading is rarely an incident. Three rules shape the
alerts:

- `Hysteresis(0.99, 0.9)`: the alert starts when the value reaches 0.99
  and lasts until it falls below 0.9.
- `ConsecutiveAnomalies(3)`: an alert only after three in a row.
- `AlertCooldown(100)`: after an alert has gone out, none for the next 100
  readings, so one incident is one page.

```python
from fugaxml.alerts import AlertCooldown, ConsecutiveAnomalies, Hysteresis

model = (
    StandardScaler(schema)
    | RobustRandomCutForest(schema)
    | ConformalScoreCalibrator(window_size=1000)
    | Hysteresis(0.99, 0.9)
    | ConsecutiveAnomalies(3)
    | AlertCooldown(100)
)
scores, values, alerts = model.update_many(X)
report(alerts)
```

<!-- output -->
```text
incidents detected: 5 of 5   median delay: 2 readings   false alarms: 0 (0.0 per 1,000 readings)
```

`update_many` is `update` over the rows of an array: the same results,
returned as three arrays.

The hysteresis is what makes "three in a row" work here. The readings of
an incident enter the window of the calibrator, and after a few of them
the next ones no longer rank in the top 1 %, only well above normal: with
`StaticThreshold(0.99)` in its place, the same pipeline finds three incidents
of the five.

## Other thresholds

| Threshold | Alerts when |
|---|---|
| `StaticThreshold(t)` | the value is at least `t` |
| `QuantileThreshold(q)` | the value is above the quantile `q` of the last values |
| `AdaptiveThreshold(k)` | the value is more than `k` standard deviations above the mean of the last values |
| `DynamicThreshold()` | the smoothed value stands out in the last window (Hundman et al., 2018; made for forecast errors) |

`QuantileThreshold` and `AdaptiveThreshold` work on raw scores too, with
no calibrator:

```python
from fugaxml.alerts import AdaptiveThreshold

model = RobustRandomCutForest(schema) | AdaptiveThreshold(3.0) | ConsecutiveAnomalies(3) | AlertCooldown(100)
report(model.update_many(X)[2])
```

<!-- output -->
```text
incidents detected: 5 of 5   median delay: 2 readings   false alarms: 0 (0.0 per 1,000 readings)
```

## Several detectors at once

Give each detector its calibrator and combine the calibrated values:

```python
from fugaxml.alerts import AnomalyEnsemble

ensemble = AnomalyEnsemble([
    RobustRandomCutForest(schema) | ConformalScoreCalibrator(1000),
    Loda(schema) | ConformalScoreCalibrator(1000),
], combine="max")
model = ensemble | Hysteresis(0.995, 0.9) | ConsecutiveAnomalies(3) | AlertCooldown(100)
report(model.update_many(X)[2])
```

<!-- output -->
```text
incidents detected: 5 of 5   median delay: 2 readings   false alarms: 5 (0.5 per 1,000 readings)
```

The maximum of two calibrated values is above 0.99 more often than either
of them, which is why the threshold is higher here and there are still
more false alarms than with one detector. On this stream the second
detector adds nothing; an ensemble pays when its members miss different
incidents.

## Saving a pipeline

The calibrators and the rules have state (windows, counters). `pickle`
saves the whole pipeline, and the restored one continues exactly where the
first stopped:

```python
import pickle

def build():
    return RobustRandomCutForest(schema) | ConformalScoreCalibrator(1000) | Hysteresis(0.99, 0.9) | ConsecutiveAnomalies(3)

expected = build().update_many(X)[2]

stopped = build()
first = stopped.update_many(X[:5_000])[2]
restored = pickle.loads(pickle.dumps(stopped))
second = restored.update_many(X[5_000:])[2]
print("same alerts after restoring:", np.array_equal(np.concatenate([first, second]), expected))
```

<!-- output -->
```text
same alerts after restoring: True
```

## A detector that starts again after a change

`DriftAdaptiveDetector(schema, RobustRandomCutForest)` watches the scores
of its detector with a drift detector and, when they change, trains a new
one beside it and swaps them after `warm_up` instances. The detectors of
FugaxML already forget old data by themselves (a window, a forest of
fixed size), and in [the measurements](../reports/2026-12-23-anomaly-alerts.md)
it did not help them; it is there for a detector that does not forget.

## What to remember

- Calibrate before you threshold: the same threshold then works for any
  detector.
- `ConformalScoreCalibrator` promises an alert rate on normal data and
  nothing else. If more than 1 % of your readings are anomalous, a
  threshold at 0.99 cannot find them all.
- No rule is right everywhere. On a stream with autocorrelated noise the
  hysteresis recipe above kept the incidents and raised ten times the
  false alarms of plain "three in a row", and `AnomalyLikelihood` did
  better than both (see the report). Try two or three on your own data.
- Measure with `incident_metrics`, and look at false alarms and detected
  incidents together: either one alone is easy to make perfect.
- [The report](../reports/2026-12-23-anomaly-alerts.md) compares the
  calibrators and the rules on real and synthetic data, with what did not
  work.
