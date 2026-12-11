# Readings at irregular times

A sensor seldom reports like a clock: reports are lost, the network goes
down, the device sleeps. Forecasting models read values at a fixed step.
`OnlineForecaster` takes each reading with its timestamp and puts it on a
grid of the step you choose. This page needs the PyTorch backend
(`pip install 'fugaxml[foundation]'`) and downloads a model of about
35 MB the first time, so its model blocks are not run with the other
examples; their output is from a run on CPU.

## The data

A room temperature over six days, reported about every minute. Four
reports of ten are lost, and on the fourth day the sensor is silent for
thirty hours.

```python
import numpy as np

rng = np.random.default_rng(0)
minutes = np.cumsum(rng.exponential(1.0, 9_000))                 # about one reading per minute
minutes = minutes[rng.random(len(minutes)) > 0.4]                 # four of ten are lost
minutes = minutes[(minutes < 4_000) | (minutes > 5_800)]          # thirty hours of silence
minutes = minutes[minutes < 8_640]
degrees = 21 + 3 * np.sin(2 * np.pi * minutes / 1440) + rng.normal(0, 0.2, len(minutes))
gaps = np.diff(minutes)
print(f"{len(minutes)} readings, gap between them: median {np.median(gaps):.1f} minutes, longest {gaps.max() / 60:.1f} hours")
```

<!-- output -->
```text
4170 readings, gap between them: median 1.2 minutes, longest 30.0 hours
```

## Readings with their timestamps

`frequency` is the length of one step, in the unit of the timestamps
(here minutes; dates work too). Readings in the same step are averaged,
and a step without readings is a missing value.

<!-- skip -->
```python
from fugaxml.foundation import FoundationModel, OnlineForecaster


def forecaster(context_length=512):
    model = FoundationModel.from_pretrained("amazon/chronos-bolt-tiny", backend="torch")
    return OnlineForecaster(model, prediction_length=8, context_length=context_length, frequency=15.0)


f = forecaster()
for minute, value in zip(minutes[:1500], degrees[:1500]):
    f.update(value, timestamp=minute)
quantiles = f.forecast()                                            # levels 0.1, 0.5 and 0.9 of the next 8 steps of 15 minutes
print("next steps begin at minute:", np.round(f.forecast_timestamps()[:3], 0))
print("median forecast:", quantiles[1].round(1))
```

```text
next steps begin at minute: [2522. 2537. 2552.]
median forecast: [17.8 17.9 17.9 17.9 17.9 17.9 18.  18.1]
```

## After a silence

A forecaster needs a reading within its context: `ready` says whether it
has one, and `forecast()` raises when it has not. That is the case before
the first reading, and at any moment of a silence longer than the
context. The first reading after the silence is enough to forecast again.

<!-- skip -->
```python
f = forecaster(context_length=64)                                   # 64 steps of 15 minutes: 16 hours
print("no reading yet:", f.ready)
before = minutes < 4_000
for minute, value in zip(minutes[before], degrees[before]):
    f.update(value, timestamp=minute)
back = int(before.sum())
f.update(degrees[back], timestamp=minutes[back])                    # the first reading after thirty hours
print("first reading after the silence:", f.ready, f.forecast()[1].round(1)[:4])
```

```text
no reading yet: False
first reading after the silence: True [21.4 21.4 21.4 21.4]
```

## How good are the forecasts

`rolling_origin_evaluation` forecasts from successive origins and scores
each forecast against the readings that followed. With timestamps,
`start` and `step` count steps of the grid, and origins without anything
to forecast from are skipped and counted.

<!-- skip -->
```python
from fugaxml.foundation import LoRA, rolling_origin_evaluation

for name, f in {"frozen, context of 16 hours": forecaster(64), "frozen, context of 5 days": forecaster(512)}.items():
    scores = rolling_origin_evaluation(f, degrees, start=96, step=8, timestamps=minutes)
    print(f"{name:28s} error {np.mean(scores['mae']):.2f} degrees over {len(scores['origins'])} forecasts, {scores['skipped_origins']} origins skipped")

model = FoundationModel.from_pretrained("amazon/chronos-bolt-tiny", backend="torch")
adapted = OnlineForecaster(model, 8, 512, frequency=15.0, adapter=LoRA(rank=4, alpha=8), learning_rate=1e-4, seed=1)
scores = rolling_origin_evaluation(adapted, degrees, start=96, step=8, timestamps=minutes)
print(f"{'adapted online with LoRA':28s} error {np.mean(scores['mae']):.2f} degrees over {len(scores['origins'])} forecasts, {adapted.telemetry['updates']} training steps")
```

```text
frozen, context of 16 hours  error 0.27 degrees over 45 forecasts, 7 origins skipped
frozen, context of 5 days    error 0.13 degrees over 46 forecasts, 0 origins skipped
adapted online with LoRA     error 0.14 degrees over 46 forecasts, 33 training steps
```

- Choose the step so that the context covers the cycles of the series: a
  room follows the day, and a context of 16 hours does not see one.
- `adapter=LoRA(...)` trains small adapters inside the model as the
  readings arrive. On real sensor data it lowered the error by 1 to 4 %
  with a learning rate of 1e-5.

More in the [forecasting guide](../foundation-forecasting.md#timestamps-and-irregular-sampling)
and its [report](../reports/2026-12-10-foundation-forecasting.md#irregular-at-the-source),
measured on the motes of the Intel Lab network.
