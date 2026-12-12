# Forecasting a series as it arrives

How to forecast a time series value by value with a pretrained forecaster:
keeping the forecast up to date, adapting the model to the series while it
runs, using other variables and covariates, and dealing with missing values
and series of different lengths.

Needs the PyTorch backend: `pip install 'fugaxml[foundation]'`. Everything
runs on CPU; pass `device="cuda"` to `from_pretrained` for a GPU.

| What | Models | Status |
|---|---|---|
| Quantile forecasts, value by value (`OnlineForecaster`, frozen) | every model with forecasting, on either backend; custom models with a `forecast` function | implemented and tested |
| Online adaptation of the forecaster with LoRA | Chronos-Bolt, Chronos-2, Chronos-3 (PyTorch) | implemented, tested and measured; helps only in some cases, see [the measurements](#does-adapting-help) |
| Several variables forecast jointly; past and known-future covariates | Chronos-2, Chronos-3 (PyTorch) | implemented, tested and measured |
| Missing values | masks: the Chronos families on PyTorch; forward filling: any model | implemented, tested and measured |
| Embedding series of different lengths, or with gaps | every model | implemented and tested |

`model.capabilities` says what a model can do: `"forecasting"`, and
`"forecast_adaptation"` if `OnlineForecaster` can train it.

## A forecast that follows the series

```python
import numpy as np

from fugaxml.foundation import FoundationModel, OnlineForecaster

# An hourly series: a daily cycle whose shape changes at hour 720.
rng = np.random.default_rng(0)
t = np.arange(1440)
series = np.where(t < 720, 10 + 3 * np.sin(2 * np.pi * t / 24), 14 + 2 * np.sign(np.sin(2 * np.pi * t / 37))) + rng.normal(0, 0.3, len(t))

model = FoundationModel.from_pretrained("amazon/chronos-bolt-tiny", backend="torch")
forecaster = OnlineForecaster(model, prediction_length=24, context_length=512)

for value in series[:600]:
    forecaster.update(value)               # one new value of the series

quantiles = forecaster.forecast()          # the next 24 values, from the values so far
print(quantiles.shape)                     # (levels, 24): the 0.1, 0.5 and 0.9 quantiles
print("median of the next 3 hours:", quantiles[1, :3].round(2), " what happened:", series[600:603].round(2))
```

<!-- output -->
```text
(3, 24)
median of the next 3 hours: [10.04 10.8  11.48]  what happened: [ 9.65 10.37 11.43]
```

- `update(value)` gives the forecaster the next observed value. Pass
  `float("nan")` when a value was not observed.
- `forecast()` reads only the last `context_length` values given to
  `update`. It can be called at any time, any number of times.
- Memory is bounded: the forecaster keeps `context_length +
  prediction_length` values and nothing older.

## Adapting the model to the series

With an adapter the forecaster also learns from the series:

```python
from fugaxml.foundation import LoRA, rolling_origin_evaluation


def evaluate(adapter):
    model = FoundationModel.from_pretrained("amazon/chronos-bolt-tiny", backend="torch")
    forecaster = OnlineForecaster(model, prediction_length=24, context_length=512, adapter=adapter, learning_rate=1e-4)
    return rolling_origin_evaluation(forecaster, series, start=240), forecaster


frozen, _ = evaluate(None)
adapted, forecaster = evaluate(LoRA(rank=4, alpha=8))
print(frozen["protocol"])
print(f"frozen   MASE {frozen['mase']:.3f}  WQL {frozen['wql']:.4f}")
print(f"adapted  MASE {adapted['mase']:.3f}  WQL {adapted['wql']:.4f}  ({forecaster.telemetry['updates']} steps)")
```

<!-- output -->
```text
rolling origin, step 24, horizon 24
frozen   MASE 2.615  WQL 0.0818
adapted  MASE 2.467  WQL 0.0760  (86 steps)
```

**When it predicts and when it learns.** Every `update_every` values (16 by
default) the forecaster takes one gradient step on the model's own
forecasting loss (the quantile loss the model was pretrained with). The
training pair is cut from values that have already been observed: the
newest `prediction_length` values are the target and the values before them
the context. Up to `batch_size - 1` earlier pairs from a reservoir of
`replay_buffer_size` pairs are added to the step. No value is used as a
target before it has been given to `update`, so a forecast never depends on
anything at or after the moment it is made.

**Rolling-origin evaluation.** `rolling_origin_evaluation(forecaster, series,
start, step)` is the honest way to score it: at each origin it gives the
forecaster exactly the values before the origin, asks for the forecast, and
only then reveals the next values. It returns per-origin absolute errors,
`mase` (error divided by the mean one-step change of the past values; below
1 is better than repeating the last value one step ahead) and `wql`
(weighted quantile loss; lower is better). Use the same call with
`adapter=None` for the frozen baseline, as above.

| Parameter of `OnlineForecaster` | Default | Meaning |
|---|---|---|
| `prediction_length` | | steps to forecast; at most the model's limit (64 for Bolt, 1,024 for Chronos-2 and 3) |
| `context_length` | 512 | values read by a forecast and kept in memory |
| `adapter` | `None` | `None`: frozen. `LoRA(...)`: adapt the encoder |
| `learning_rate` | 1e-5 | of the adapters |
| `update_every` | 16 | values between steps |
| `batch_size` | 8 | pairs per step (one new, the rest replayed) |
| `replay_buffer_size` | 256 | pairs kept for replay; 0 disables it |
| `gradient_clip` | 1.0 | gradient norm limit; `None` disables it |
| `quantile_levels` | (0.1, 0.5, 0.9) | levels returned by `forecast()` |
| `min_context` | 32 | a pair needs this many context values, so nothing is trained before `min_context + prediction_length` values |

Errors: a model without forecasting, a `prediction_length` outside the
model's range, an adapter with Chronos-T5, a custom model or the Candle
backend (`ValueError` naming what is supported), an infinite value in
`update`, and `forecast()` before any observed value.

### Does adapting help?

Measured with rolling origins every 24 steps over 6,000 values, horizon 24,
context 512, LoRA rank 4, three seeds for the adapted runs (RTX 4060, torch
2.11; [report](reports/2026-12-10-foundation-forecasting.md)). MASE, lower
is better:

| Model | Series | Frozen | LoRA, rate 1e-5 | LoRA, rate 1e-4 |
|---|---|---|---|---|
| Chronos-Bolt tiny | ETTh1 (real) | 2.292 | 2.285 | 2.270 |
| Chronos-Bolt tiny | synthetic, changes half way | 2.043 | 1.612 | 1.206 |
| Chronos-2 small | ETTh1 | 2.251 | 2.248 | 2.338 |
| Chronos-2 small | synthetic | 0.616 | 0.607 | 0.622 |
| Chronos-3 tiny | ETTh1 | 2.255 | 2.247 | 2.337 |
| Chronos-3 tiny | synthetic | 0.648 | 0.647 | 0.694 |

In words: adapting helped a lot where the frozen model was weak (Bolt tiny
on the synthetic series: 41 % lower error with rate 1e-4), did nothing
measurable on the real series, and a rate of 1e-4 made Chronos-2 and
Chronos-3 about 4 % worse. That is why the default rate is 1e-5 and the
default is no adapter. Always compare with the frozen forecaster on your own
series before keeping the adapter. It costs 3 to 5 times the time of the
frozen forecaster.

## Several variables and covariates

Chronos-2 and Chronos-3 can use other series to forecast one. Through
`model.forecast_quantiles`:

```python
model2 = FoundationModel.from_pretrained("autogluon/chronos-2-small", backend="torch")

hours = np.arange(600 + 24) % 24
load = series[:600]
temperature = 20 + 5 * np.sin(2 * np.pi * np.arange(600) / 24) + rng.normal(0, 0.5, 600)

alone = model2.forecast_quantiles(load, 24)
joint = model2.forecast_quantiles(np.stack([load, temperature]), 24)
with_covariates = model2.forecast_quantiles(
    load, 24,
    past_covariates={"temperature": temperature, "hour": hours[:600]},
    future_covariates={"hour": hours[600:]},      # the calendar is known in advance
)
print(alone.shape, joint.shape, with_covariates.shape)
```

<!-- output -->
```text
(3, 24) (2, 3, 24) (3, 24)
```

- **Several variables:** a 2-D `context` of shape `(variables, length)` is
  one series with several variables, forecast together. The result is
  `(variables, levels, prediction_length)`. It is **not** a batch: to
  forecast independent series, call once per series.
- **Past covariates:** a dict of name to a 1-D array with one value per time
  step of `context`. They help the forecast but are not forecast.
- **Known-future covariates:** a dict with the values, for the
  `prediction_length` steps to come, of some of the past covariates (same
  names). Use them for what is known in advance: the calendar, a planned
  price, a weather forecast.
- **Alignment:** there are no timestamps. Everything is aligned by position:
  the last value of `context` and of every past covariate is the same time
  step, and the first value of a future covariate is the step right after.
  Passing arrays of the wrong length raises `ValueError` naming the
  covariate.
- Numeric covariates were verified. The Chronos package also accepts
  categorical covariates as arrays of strings; they are passed through but
  were not verified here.
- Chronos-T5, Chronos-Bolt and custom models raise `ValueError` for a 2-D
  context or covariates. The call with a single series is unchanged.

Measured on ETTh1 (oil temperature, with six load variables; MASE over 207
origins): Chronos-3 tiny 2.255 alone, 2.223 with the six loads as past
covariates, 2.246 with the hour known ahead; Chronos-2 small 2.251, 2.238
and 2.234. Gains of about 1 %: on this dataset the other variables add
little. Forecasting the seven variables jointly gives the target the same
forecast as using the other six as past covariates.

### In `OnlineForecaster`, frozen or adapting

`OnlineForecaster` keeps the buffers for you, and adapts with them:

```python
from fugaxml.foundation import rolling_origin_evaluation

rng = np.random.default_rng(1)
plan = np.repeat(rng.uniform(-1, 1, 50), 12)                  # a set point that changes every 12 steps, known in advance
room = np.cumsum(rng.normal(0, 0.05, 600))                    # something measured, not known in advance
output = 10 + 2 * plan + 0.5 * room + rng.normal(0, 0.1, 600)

def chronos2():   # a fresh model for each forecaster: adapters are inserted into the model object
    return FoundationModel.from_pretrained("autogluon/chronos-2-small", backend="torch")


forecaster = OnlineForecaster(chronos2(), prediction_length=12, context_length=256, adapter=LoRA(rank=4),
                              past_covariates=["room"], future_covariates=["plan"])
for t in range(300):
    forecaster.update(output[t], {"room": room[t], "plan": plan[t]})      # one value of each per step
quantiles = forecaster.forecast({"plan": plan[300:312]})                  # the next 12 values of what is known ahead
print(quantiles.shape, forecaster.telemetry["updates"])

frozen = OnlineForecaster(chronos2(), 12, 256, past_covariates=["room"], future_covariates=["plan"])
scores = rolling_origin_evaluation(frozen, output, start=300, covariates={"room": room, "plan": plan})
alone = rolling_origin_evaluation(OnlineForecaster(chronos2(), 12, 256), output, start=300)
print(f"MASE with covariates {scores['mase']:.2f}, alone {alone['mase']:.2f}")
```

<!-- output -->
```text
(3, 12) 17
MASE with covariates 0.86, alone 6.23
```

- `past_covariates` and `future_covariates` are lists of names. A name is in
  one of them: past-only (measured, never known ahead) or known ahead.
- `update(value, covariates)` takes one value of every covariate for that
  step; a missing name raises. `forecast(future_covariates)` needs the next
  `prediction_length` values of each covariate declared as known ahead, and
  only of those.
- `variates=n` makes the series a vector: `update` takes `n` values,
  `forecast` returns `(n, levels, prediction_length)`.
- **When adapting**, a training pair is cut from steps already given, with
  the covariates of those same steps. The loss is computed on the variables
  only. The future values of a past-only covariate are never given to the
  model, in training as in forecasting; those of a known-ahead covariate
  are, because at forecast time they will be known too. The tests check
  both (changing the future of a past-only covariate changes no loss).
- `rolling_origin_evaluation(forecaster, series, start, covariates=...)`
  does the bookkeeping: at each origin it gives `forecast` only the
  known-ahead values of the steps being forecast.
- Chronos-2 and Chronos-3 only; Chronos-Bolt raises.

Measured (MASE, 207 origins, LoRA rank 4, three seeds; frozen / rate 1e-5 /
rate 1e-4):

| | Chronos-2 small | Chronos-3 tiny |
|---|---|---|
| ETTh1, `OT` alone | 2.251 / 2.248 / 2.361 | 2.255 / 2.247 / 2.338 |
| ETTh1, `OT` with six loads (past) and the hour (known ahead) | 2.238 / 2.263 / 2.378 | 2.223 / 2.216 / 2.345 |
| ETTh1, seven variables jointly (mean of the seven) | 1.566 / 1.548 / 1.630 | 1.501 / 1.502 / 1.660 |
| A series that follows a plan, alone | 3.690 / 3.588 / 4.134 | 3.434 / 3.429 / 3.731 |
| The same, its plan known ahead | 0.794 / 0.722 / 0.709 | 0.735 / 0.660 / 0.601 |

On the series that follows a plan the covariate is what matters (0.79
against 3.69 without it), and adapting on top gains another 9 to 18 %. On
ETTh1 nothing changes by more than about 1 % at 1e-5, and 1e-4 is 4 to 11 %
worse, as without covariates. Details in the
[report](reports/2026-12-10-foundation-forecasting.md#adapting-with-covariates-and-several-variables).

## Timestamps and irregular sampling

The models read values at a fixed step. When observations arrive at
irregular times, give the forecaster the length of one step and it puts
them on that grid:

```python
irregular = OnlineForecaster(FoundationModel.from_pretrained("amazon/chronos-bolt-tiny", backend="torch"),
                             prediction_length=6, frequency=np.timedelta64(1, "h"))
start = np.datetime64("2026-03-01T00:00")
for minutes, value in [(0, 20.1), (25, 20.5), (65, 21.0), (130, 21.8), (310, 23.0)]:
    irregular.update(value, timestamp=start + np.timedelta64(minutes, "m"))
print(np.round(np.concatenate(list(irregular._history)), 2))     # the steps that are complete
print(irregular.forecast().shape, irregular.forecast_timestamps()[0])
```

<!-- output -->
```text
[20.3 21.  21.8  nan  nan]
(3, 6) 2026-03-01T06:00
```

- The grid starts at the first timestamp. Observations in the same step are
  averaged (20.1 and 20.5 above), and a step without any is a missing value
  (hours 3 and 4), which the Chronos models mask and other models get
  forward-filled.
- `forecast()` covers the steps after the one in progress, and
  `forecast_timestamps()` says where each begins.
- `frequency` and the timestamps are numbers, `datetime` with `timedelta`,
  or `numpy.datetime64` with `numpy.timedelta64`. A timestamp before the
  step in progress raises: observations must come in time order, up to one
  step.
- Adaptation, covariates and checkpoints work as without timestamps; a
  covariate is averaged and left missing in the same way.
- Choose the step yourself: there is no automatic choice. It can be as
  fine as the forecast needs: in the measurement below, a grid on which 6
  to 8 steps of 10 were empty did as well as a coarser one.
- `rolling_origin_evaluation(forecaster, values, start, step,
  timestamps=times)` evaluates on the grid: `start` and `step` count grid
  steps, and each forecast is scored against the mean of the observations
  of every later step that has any.

Measured on ETTh1's oil temperature observed at random times instead of
every hour (frozen models, error on the true signal, which the forecaster
never sees): with as many observations as hours the error was 11 to 16 %
above that of the hourly series, and with a quarter of them 25 to 37 %.
Details in the
[report](reports/2026-12-10-foundation-forecasting.md#irregular-sampling).

On data that are irregular at their source (the temperature reported by
four motes of the Intel Lab network, about every 31 seconds with many
reports lost and a silence of a day), frozen models on a 5-minute grid
were 20 % below repeating the last reading, and adapting online with a
rate of 1e-5 lowered the error another 1 to 4 %. There the grid mattered:
choose it so that the context covers the cycles of the series
([report](reports/2026-12-10-foundation-forecasting.md#irregular-at-the-source)).

After a silence longer than the context there is nothing to forecast
from: `forecaster.ready` is False and `forecast()` raises until a new
observation arrives. `rolling_origin_evaluation` skips such origins and
counts them in `skipped_origins`.

## Missing values

By default a NaN raises, as before. Two options, for forecasts
(`forecast_quantiles(..., missing=...)`):

| `missing` | What it does | Where |
|---|---|---|
| `"error"` (default) | raises `ValueError` | everywhere |
| `"mask"` | the model treats the NaN as not observed | the Chronos families on the PyTorch backend |
| `"ffill"` | each NaN becomes the last observed value before it; the values before the first observed one are cut. It uses the past only | any model and backend |

```python
gaps = load.copy()
gaps[100:148] = np.nan                       # two days without data
gaps[590] = np.nan

masked = model2.forecast_quantiles(gaps, 24, missing="mask")
filled = model2.forecast_quantiles(gaps, 24, missing="ffill")
print("largest difference between the two medians:", float(np.abs(masked[1] - filled[1]).max().round(3)))

try:
    model2.forecast_quantiles(np.full(600, np.nan), 24, missing="mask")
except ValueError as error:
    print("all missing:", error)
```

<!-- output -->
```text
largest difference between the two medians: 0.053
all missing: a series with no observed value cannot be used
```

`OnlineForecaster` uses `"mask"` on its own when its history has NaN, also
in training, where a missing target value is left out of the loss. A series
with no observed value at all, and infinite values, always raise. With
covariates use `"mask"`; `"ffill"` raises there because it would shorten the
context but not the covariates.

Which one is better? Measured on ETTh1 with 10 % of the values removed,
scored against the complete data (MASE; the first column is the model on
complete data):

| Model | Complete | 10 % at random: mask | ffill | Runs of 48: mask | ffill |
|---|---|---|---|---|---|
| Chronos-Bolt tiny | 2.292 | 2.435 | 2.304 | 2.402 | 2.510 |
| Chronos-2 small | 2.251 | 2.386 | 2.267 | 2.383 | 2.505 |
| Chronos-3 tiny | 2.255 | 2.313 | 2.278 | 2.394 | 2.529 |
| Chronos-T5 tiny | 2.350 | 2.388 | 2.377 | 2.473 | 2.587 |

For isolated missing values forward filling was better in all four models;
for long gaps masking was better in all four.

## Series of different lengths, and gaps, in embeddings

`model.embed` accepts a list of series of different lengths. Rows are never
padded: rows of the same length go through the model together, so padding
never reaches the pooled embedding, and each row's embedding equals what
embedding it alone gives.

```python
rows = [series[:48], series[100:164], series[200:230]]
print(model.embed(rows).shape)

with_gap = series[:64].copy()
with_gap[:4] = with_gap[30:33] = np.nan
print(model.embed(with_gap, missing="ffill").shape)
```

<!-- output -->
```text
(3, 256)
(256,)
```

For embeddings `missing` is `"error"` (default), `"ffill"` or `"mask"`:

```python
masked = model.embed(with_gap, missing="mask")
print(masked.shape, np.allclose(model.embed(np.r_[np.full(16, np.nan), series[16:64]], missing="mask"), model.embed(series[16:64]), atol=1e-4))
```

<!-- output -->
```text
(256,) True
```

`"mask"` (the Chronos families on the PyTorch backend) lets the model treat
NaN as not observed, and the embedding is the mean over the positions that
hold observed values only: a value for Chronos-T5, a patch with at least
one observed value for the others. So a series whose first 16 values are
missing gets the embedding of the rest of it alone, as the example prints.
The learners take the same option: `OnlineAdapterLearner(..., missing="mask")`,
`DriftAwareFoundationLearner(..., missing="mask")` and
`OnlineTransferLearner(..., missing="mask")` (which also takes `"ffill"`).
The built-in Rust backend and `from_torch` models have no mask and raise.
A row with no observed value raises.

Which to use, measured with a random forest on frozen embeddings of two
UCR datasets with 10 to 50 % of each series removed (accuracy with the
mask minus accuracy with forward filling, in points, mean of six cases):

| Missing values | Chronos-T5 tiny | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny |
|---|---|---|---|---|
| Single values at random | -0.1 | -1.8 | -1.0 | -1.7 |
| One long gap per series | +4.9 | +0.5 | +2.3 | +0.7 |

Forward filling is a little better when single readings are lost; the mask
is better when a stretch is missing, most of all for Chronos-T5 (87.3
against 74.3 % on ECG5000 with half of each series missing). Full tables in
the [report](reports/2026-12-11-foundation-missing-embeddings.md).

## Custom models

A model wrapped with `FoundationModel.from_torch(..., forecast=fn)` works
with `forecast_quantiles` and with a frozen `OnlineForecaster`. With
`forecast_loss=fn` as well, the model's own training loss, the forecaster
can adapt it with LoRA. TimesFM has a ready loader that brings both:

<!-- skip -->
```python
from fugaxml.foundation import load_timesfm

forecaster = OnlineForecaster(load_timesfm(device="cuda"), prediction_length=24,
                              adapter=LoRA(rank=4, target_modules=("q_proj", "v_proj")))
```

Measured with TimesFM 2.5 (MASE, frozen / rate 1e-5 / rate 1e-4, three
seeds): ETTh1 2.272 / 2.255 / 2.238, and the synthetic series whose
pattern changes 0.784 / 0.766 / 0.745. Small gains, 1 to 5 %, for about
four times the time; on ETTh1 at 1e-4 the quantile loss got 2 % worse
while the median got better. See the
[report](reports/2026-12-10-foundation-forecasting.md#adapting-timesfm)
and [custom models](foundation-custom-models.md).

## Common mistakes

- Evaluating an adapted forecaster on values it has already trained on. Use
  `rolling_origin_evaluation`.
- Turning adaptation on without a frozen baseline. It often does not help.
- Passing several independent series as a 2-D context. That asks for joint
  modelling of one multivariate series.
- Future covariates that are not really known in advance (the actual
  temperature instead of its forecast): that leaks the future.

## Tests

`python/tests/test_foundation_forecasting.py`: training lowers the model's
loss and never uses the future (a forecast is unchanged when later values
are changed), the frozen forecaster and every refusal, rolling origins give
each forecast only the past, several variables and covariates, missing
values (partly, fully, infinite) for the four architectures, different
lengths, custom forecast functions and losses, timestamps on a grid,
checkpoints. Run with
`pytest python/tests/test_foundation_forecasting.py`. The measurements:
`python docs/reports/foundation/bench_forecasting.py cuda out.json`.

## Limits

- Several variables and covariates in `OnlineForecaster` need Chronos-2 or
  Chronos-3. Covariates are numeric.
- Adaptation trains LoRA in the encoder only; no full fine-tuning, and not
  for Chronos-T5. A custom model needs to bring its loss, takes one
  variable, and is not trained on pairs that have a missing value.
- Irregular observations are put on a grid you choose; there is no
  continuous-time model.
- `save_checkpoint` / `from_checkpoint` stop and resume a forecaster
  ([checkpoints](foundation-checkpoints.md#the-forecaster)); on GPU a
  resumed run is not guaranteed to be bitwise equal.
- No timestamps or irregular sampling: values are equally spaced.
