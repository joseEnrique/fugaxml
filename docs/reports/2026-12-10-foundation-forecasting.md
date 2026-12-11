# Online forecasting: adaptation, covariates and missing values

Date: 2026-12-10. Scope: `OnlineForecaster` (a pretrained forecaster on a
series that arrives value by value, frozen or adapted online with LoRA),
several variables and covariates in `forecast_quantiles`, and the two ways
of handling missing values. Guide: [foundation-forecasting.md](../foundation-forecasting.md).

Result: adapting the forecaster online lowered the error by 41 % in one of
six cases (Chronos-Bolt tiny on a series whose pattern changes), did nothing
measurable on the real series, and with a learning rate of 1e-4 made
Chronos-2 and Chronos-3 about 4 % worse. Covariates improved the real series
by about 1 %. For missing values, forward filling was better for isolated
gaps and the models' own masks for long gaps, in all four architectures.

## Setup

- chronos-forecasting 3.0.0, torch 2.11.0+cu128, transformers 5.27.0. The
  adaptation part ran on an RTX 4060, the others on an RTX 2070.
- Models at their pinned revisions: `amazon/chronos-bolt-tiny`,
  `autogluon/chronos-2-small`, `amazon/chronos-3-tiny`, and
  `amazon/chronos-t5-tiny` for missing values.
- Data: the first 6,000 hourly values of ETTh1 (oil temperature `OT` of an
  electrical transformer, with six load variables; from the ETDataset
  repository), and a synthetic series of 6,000 values: a wave of period 24
  with a weekly component, which at value 3,000 becomes a square wave of
  period 37 at a higher, rising level, with noise of deviation 0.3 (seed 0).
- Protocol: rolling origin. Origins every 24 values from value 1,024 (207
  origins), horizon 24, the 512 values before the origin as context. At each
  origin the forecaster has received exactly the values before it.
- Metrics: MASE (absolute error of the median forecast divided by the mean
  absolute one-step change of the values before the origin, averaged over
  origins) and WQL (weighted quantile loss over the levels 0.1, 0.5 and
  0.9). Lower is better for both.
- `python docs/reports/foundation/bench_forecasting.py DEVICE OUT.json [adapt|covariates|missing]`;
  raw output in `foundation/results_forecasting_adapt.json` and
  `foundation/results_forecasting.json`.

## Adapting the forecaster

LoRA of rank 4 in the encoder, one step every 16 values on the newest
(context, next 24 values) pair plus 7 replayed pairs, trained on the model's
own quantile loss. Three seeds for the adapted runs (mean; the deviation
across seeds is at most 0.006 except where given); the frozen forecaster is
deterministic. 370 steps per run.

MASE:

| Model | Series | Frozen | LoRA, rate 1e-5 | LoRA, rate 1e-4 |
|---|---|---|---|---|
| Chronos-Bolt tiny | ETTh1 | 2.292 | 2.285 | 2.270 |
| Chronos-Bolt tiny | synthetic | 2.043 | 1.612 | 1.206 |
| Chronos-2 small | ETTh1 | 2.251 | 2.248 | 2.338 |
| Chronos-2 small | synthetic | 0.616 | 0.607 | 0.622 |
| Chronos-3 tiny | ETTh1 | 2.255 | 2.247 | 2.337 (± 0.032) |
| Chronos-3 tiny | synthetic | 0.648 | 0.647 | 0.694 (± 0.021) |

WQL:

| Model | Series | Frozen | LoRA, rate 1e-5 | LoRA, rate 1e-4 |
|---|---|---|---|---|
| Chronos-Bolt tiny | ETTh1 | 0.078 | 0.077 | 0.077 |
| Chronos-Bolt tiny | synthetic | 0.054 | 0.043 | 0.033 |
| Chronos-2 small | ETTh1 | 0.076 | 0.076 | 0.082 |
| Chronos-2 small | synthetic | 0.017 | 0.016 | 0.017 |
| Chronos-3 tiny | ETTh1 | 0.077 | 0.077 | 0.082 |
| Chronos-3 tiny | synthetic | 0.017 | 0.017 | 0.018 |

Mean absolute error on the synthetic series, before and after its change at
3,000:

| Model | | First half | Second half |
|---|---|---|---|
| Chronos-Bolt tiny | frozen | 0.316 | 1.737 |
| | LoRA 1e-4 | 0.307 | 0.952 |
| Chronos-2 small | frozen | 0.302 | 0.389 |
| | LoRA 1e-5 | 0.298 | 0.383 |
| Chronos-3 tiny | frozen | 0.313 | 0.412 |
| | LoRA 1e-5 | 0.310 | 0.414 |

Reading:

- Chronos-Bolt tiny cannot forecast the second half of the synthetic series
  well when frozen (MAE 1.74 against 0.32 before the change). Adapting it
  brings that to 0.95. Chronos-2 and Chronos-3 forecast the new pattern well
  without any training (0.39 and 0.41), and adapting them changes nothing.
- On ETTh1 no configuration moves the error by more than 1 % in the good
  direction, and a rate of 1e-4 moves Chronos-2 and Chronos-3 by 4 % in the
  bad one.
- So the default is no adapter, and the default rate with one is 1e-5,
  which was never worse than frozen by more than 0.3 %.
- Cost on the RTX 4060 for the whole run of 6,000 values and 207 forecasts:
  4 to 9 seconds frozen, 13 to 28 seconds adapted.

## Several variables and covariates

ETTh1, target `OT`, frozen models, the same 207 origins. "Hour" is the hour
of the day, given for the context and for the 24 hours to forecast.

| | Chronos-2 small MASE | WQL | Chronos-3 tiny MASE | WQL |
|---|---|---|---|---|
| The variable alone | 2.251 | 0.0759 | 2.255 | 0.0769 |
| With the six loads as past covariates | 2.238 | 0.0755 | 2.223 | 0.0747 |
| With the hour, known ahead | 2.234 | 0.0751 | 2.246 | 0.0757 |
| With both | 2.238 | 0.0752 | 2.223 | 0.0746 |
| Seven variables forecast jointly (score of `OT`) | 2.238 | 0.0755 | 2.223 | 0.0747 |

Reading: the mechanism works (the forecasts change, in the right direction),
and on this dataset the gain is small, 0.6 to 1.4 %. Forecasting the seven
variables jointly gives `OT` the same forecast as using the other six as
past covariates, as expected from how the models group series.

## Missing values

ETTh1 with 10 % of the values removed, either at random or in 12 runs of 48
consecutive values (seed 0). Forecasts are scored against the complete
data. "Mask" passes the NaN to the model; "ffill" replaces each by the last
observed value. MASE:

| Model | Complete data | At random: mask | ffill | Runs of 48: mask | ffill |
|---|---|---|---|---|---|
| Chronos-Bolt tiny | 2.292 | 2.435 | 2.304 | 2.402 | 2.510 |
| Chronos-2 small | 2.251 | 2.386 | 2.267 | 2.383 | 2.505 |
| Chronos-3 tiny | 2.255 | 2.313 | 2.278 | 2.394 | 2.529 |
| Chronos-T5 tiny | 2.350 | 2.388 | 2.377 | 2.473 | 2.587 |

Reading: with isolated missing values, the last observed value is a good
guess on an hourly series and forward filling loses 0.5 to 1.1 % against
complete data, while masking loses 1.6 to 6.2 %. With gaps of two days the
order reverses: masking loses 4.8 to 6.2 %, forward filling 9.5 to 12.1 %.

## Adapting with covariates and several variables

Added on 2026-12-11. `OnlineForecaster` with `variates`, `past_covariates`
and `future_covariates`, frozen and adapting with LoRA rank 4 (seeds 1 to 3
for the adapted runs; mean, lowest and highest in brackets). ETTh1 as
above. The "driven" series is synthetic: 6,000 values of
10 + gain x plan + noise, where the plan is a set point that changes every
12 steps and is known ahead, and the gain goes from 2 to -2 at the middle
(seed 0; `driven()` in the script). RTX 2070. For seven variables the MASE
is the mean over the seven.

MASE, Chronos-2 small:

| | Frozen | LoRA, rate 1e-5 | LoRA, rate 1e-4 |
|---|---|---|---|
| ETTh1 `OT` alone | 2.251 | 2.248 [2.247, 2.252] | 2.361 [2.336, 2.407] |
| ETTh1 `OT`, six loads (past) and the hour (known ahead) | 2.238 | 2.263 [2.253, 2.273] | 2.378 [2.331, 2.410] |
| ETTh1, seven variables jointly | 1.566 | 1.548 [1.547, 1.548] | 1.630 [1.610, 1.655] |
| Driven series alone | 3.690 | 3.588 [3.564, 3.632] | 4.134 [4.033, 4.213] |
| Driven series, its plan known ahead | 0.794 | 0.722 [0.716, 0.733] | 0.709 [0.695, 0.727] |

MASE, Chronos-3 tiny:

| | Frozen | LoRA, rate 1e-5 | LoRA, rate 1e-4 |
|---|---|---|---|
| ETTh1 `OT` alone | 2.255 | 2.247 [2.242, 2.250] | 2.338 [2.298, 2.376] |
| ETTh1 `OT`, six loads (past) and the hour (known ahead) | 2.223 | 2.216 [2.200, 2.234] | 2.345 [2.305, 2.380] |
| ETTh1, seven variables jointly | 1.501 | 1.502 [1.499, 1.506] | 1.660 [1.646, 1.678] |
| Driven series alone | 3.434 | 3.429 [3.401, 3.460] | 3.731 [3.629, 3.835] |
| Driven series, its plan known ahead | 0.735 | 0.660 [0.650, 0.667] | 0.601 [0.591, 0.616] |

- Where the covariate carries the answer (the driven series) it cuts the
  error by a factor of 4.6 to 4.7 before any adaptation, and adaptation
  with it lowers the error further: 9 and 10 % at 1e-5, 11 and 18 % at
  1e-4. This is the one case here where the higher rate is the better one:
  the relation between plan and series changes sign, and the adapters learn
  the new one.
- On ETTh1 adapting at 1e-5 changes the error by about 1 % in either
  direction, and 1e-4 makes it 4 to 11 % worse, with or without covariates
  and for one or seven variables. The conclusion of the section above
  holds: on this dataset, adaptation does not pay.
- Chronos-2 alone at 1e-4 gave 2.361 here and 2.338 in the run of the
  section above, which used another GPU: the seeds are the same, the
  hardware is not, and the difference is within the spread between seeds
  (2.336 to 2.407).
- An adapted run takes 12 to 36 s against 2 to 9 s frozen, for 207 origins.

`python docs/reports/foundation/bench_forecasting.py DEVICE OUT.json joint`;
raw output in `foundation/results_forecasting_joint.json`.

## Adapting TimesFM

Added on 2026-12-11. TimesFM 2.5 (199 M parameters) through `load_timesfm`,
adapted by `OnlineForecaster` on the model's own loss (squared error of the
mean plus the quantile loss, on scaled values), LoRA rank 4 on its query
and value projections. Same data, origins and metrics as the first section
of this report, with one difference: steps of 2 pairs instead of 8, because
8 did not fit in the 8 GB of the card next to another job. 370 steps per
run. Seeds 1 to 3 for the adapted runs (mean, lowest and highest in
brackets). RTX 2070, shared with another job, so the times are upper
bounds.

| | Frozen | LoRA, rate 1e-5 | LoRA, rate 1e-4 |
|---|---|---|---|
| ETTh1, MASE | 2.272 | 2.255 [2.251, 2.259] | 2.238 [2.227, 2.253] |
| ETTh1, WQL | 0.0780 | 0.0773 [0.0773, 0.0775] | 0.0798 [0.0784, 0.0822] |
| Synthetic, MASE | 0.784 | 0.766 [0.766, 0.768] | 0.745 [0.742, 0.749] |
| Synthetic, WQL | 0.0207 | 0.0202 [0.0201, 0.0202] | 0.0198 [0.0196, 0.0198] |
| Synthetic, absolute error after the change | 0.553 | 0.537 | 0.517 |
| Seconds | 131 to 138 | 554 to 645 | 559 to 645 |

- The mechanism works for a model outside the Chronos families: every
  adapted run is below the frozen one in MASE, on both series and for both
  rates.
- The gains are small: 0.7 and 1.5 % on ETTh1, 2.3 and 5.0 % on the
  synthetic series, most of it after its change (6.5 % less absolute error
  at 1e-4).
- On ETTh1 at 1e-4 the median improves and the quantiles do not: WQL goes
  from 0.0780 to 0.0798. At 1e-5 both improve a little.
- An adapted run takes 4 to 5 times as long as a frozen one.

`MODELS=google/timesfm-2.5-200m-transformers python docs/reports/foundation/bench_forecasting.py DEVICE OUT.json adapt`;
raw output in `foundation/results_forecasting_timesfm.json`.

## Irregular sampling

Added on 2026-12-11. What does a forecast lose when the series is observed
at irregular times? `OnlineForecaster(frequency=...)` puts the
observations on a grid; frozen models.

- ETTh1's `OT` is taken as a continuous signal (straight lines between its
  hourly values). Observation times are a Poisson process of a given rate
  per hour over the 6,000 hours (seeds 1 to 3 for the times); each
  observation is the value of the signal at its time.
- The forecaster's grid is 1, 2 or 4 hours; the context is the last 512
  hours and the horizon the next 24, in steps of the grid. 207 origins,
  one per day, through `rolling_origin_evaluation(..., timestamps=...)`.
- Forecasts are scored against the true means of the signal, which the
  forecaster never sees: mean absolute error of the median forecast, in
  degrees, on means of 4 hours (comparable between grids), and on hourly
  means for the grid of 1 hour. "Every hour" is the reference: one
  observation per hour, nothing missing. These scores are not comparable
  with the MASE of the other sections, where the target is the hourly
  value itself.

Absolute error on 4-hour means, grid of 1 hour (mean of three seeds):

| Observations | Empty steps | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny |
|---|---|---|---|---|
| Every hour | 0 % | 1.703 | 1.664 | 1.671 |
| 4 per hour on average | 2 % | 1.725 | 1.702 | 1.691 |
| 1 per hour | 37 % | 1.976 | 1.915 | 1.850 |
| 1 every 2 hours | 61 % | 2.131 | 2.099 | 1.954 |
| 1 every 4 hours | 78 % | 2.296 | 2.271 | 2.093 |

The same observations on coarser grids:

| Observations | Grid | Empty steps | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny |
|---|---|---|---|---|---|
| 1 every 2 hours | 1 hour | 61 % | 2.131 | 2.099 | 1.954 |
| 1 every 2 hours | 2 hours | 37 % | 2.136 | 2.080 | 1.967 |
| 1 every 2 hours | 4 hours | 14 % | 2.246 | 2.104 | 1.971 |
| 1 every 4 hours | 1 hour | 78 % | 2.296 | 2.271 | 2.093 |
| 1 every 4 hours | 2 hours | 61 % | 2.298 | 2.220 | 2.155 |
| 1 every 4 hours | 4 hours | 37 % | 2.366 | 2.234 | 2.128 |

- The loss is gradual. With as many observations as hours, but at random
  times (37 % of the steps empty), the error is 11 to 16 % above the
  reference; with a quarter of them (78 % empty), 25 to 37 %.
- Four observations per hour, averaged within each step, give the
  reference within 1 to 2 %.
- A coarser grid does not help: with the same observations, grids of 1, 2
  and 4 hours are within 3 % of each other for Chronos-2 and Chronos-3
  (the spread between seeds is about as large), and for Chronos-Bolt the
  4-hour grid is 3 to 5 % worse. The models cope with steps that are
  mostly empty, so the grid can be as fine as the forecast needs.

`python docs/reports/foundation/bench_forecasting.py DEVICE OUT.json irregular`;
raw output in `foundation/results_forecasting_irregular.json`. Limits: one
series, sampling times made by us (independent of the signal), frozen
models, and nothing about adaptation on irregular observations.

## Irregular at the source

Added on 2026-12-11. The section above made its irregular times; here they
come with the data. The Intel Berkeley Research Lab sensor data
(http://db.csail.mit.edu/labdata/labdata.html): 54 motes reported their
temperature about every 31 seconds for five weeks, over a network that
lost many reports.

- The first 21 days (later the batteries fail and the readings drift),
  readings between 0 and 45 degrees, and the four motes with most
  readings: 46,279 to 47,672 each. Median gap between readings 30 to 31
  seconds, one gap in a hundred over 90 to 98 seconds, 10 to 28 gaps of
  more than ten minutes per mote, and one silence of 24.5 hours in all of
  them.
- Each mote is one stream: its readings go to an `OnlineForecaster` with
  their timestamps, on a grid of 2, 5 or 15 minutes; context of 512
  steps. Every 2 hours from the third day it forecasts the next 2 hours.
- A forecast is scored against the means of the readings of the four
  half hours that follow (a half hour without readings is not scored):
  mean absolute error of the median, in degrees, comparable between
  grids. "Last reading" is the same score for repeating the last reading
  before the origin. Means of the four motes; one run each (seed 1 for
  LoRA rank 4, the learner of "Adapting the forecaster").

| | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny | Last reading |
|---|---|---|---|---|
| Frozen, grid of 5 minutes | 0.829 | 0.827 | 0.830 | 1.040 |
| Frozen, grid of 2 minutes | 0.975 | 0.937 | 0.862 | 1.009 |
| Frozen, grid of 15 minutes | 0.949 | 0.843 | 0.807 | 1.038 |
| LoRA 1e-5, grid of 5 minutes | 0.821 | 0.806 | 0.799 | 1.040 |
| LoRA 1e-4, grid of 5 minutes | 0.807 | 0.818 | 0.894 | 1.040 |

- Frozen, on the 5-minute grid, the three models are 20 % below the last
  reading (779 forecasts). About one step in ten is empty, most of them
  in the long silence.
- The grid matters here, unlike in the section above: with 2 minutes the
  models are only 3 to 15 % below the last reading, and with 15 minutes
  9 to 22 %. The context is 512 steps: 17 hours with 2 minutes, 43 hours
  with 5 and more than five days with 15, and the temperature of a room
  follows the day. Chronos-3 holds best at both ends. Choose the grid so
  that the context covers the cycles of the series.
- A silence longer than the context leaves nothing to forecast from. With
  the 2-minute grid that happened at 22 origins after the day without
  readings. The evaluation used to stop there with an error; it now
  skips such origins and counts them (`skipped_origins`), and
  `forecaster.ready` tells it beforehand. The last reading is scored on
  the same origins.
- Adapting online on these readings, with the rate of 1e-5: 1.0, 2.5 and
  3.7 % below the frozen model, lower in 4, 2 and 4 of the four motes.
  With 1e-4: Chronos-Bolt 2.8 % below, Chronos-2 1.0 % below and
  Chronos-3 7.8 % above, as on the regular series, where that rate made
  Chronos-2 and Chronos-3 worse. Adaptation works on irregular
  observations as it does on regular ones: a small gain at the lower rate.
- Time for the 21 days of one mote: 3 to 6 seconds frozen, 12 to 15 with
  adaptation (372 steps).

`python docs/reports/foundation/bench_source_irregular.py DEVICE DATA_DIR OUT.json`;
raw output in `foundation/results_source_irregular.json`. Chronos-2 on an
RTX 4060, the others on an RTX 2070; torch 2.11.0+cu128. Limits: one
building and one quantity, four motes, one seed for the adapters, the
smallest models, and scores against readings, which have their own noise.

## Limits of these measurements

- One real dataset and one synthetic series; the smallest model of each
  family; one horizon and one context length.
- The adapted runs have three seeds; everything else is deterministic and
  was run once.
- LoRA rank and the step schedule were not tuned. A different schedule could
  change the picture on ETTh1.
- Covariates were numeric. Categorical covariates were not measured.
