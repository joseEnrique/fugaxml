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

## Limits of these measurements

- One real dataset and one synthetic series; the smallest model of each
  family; one horizon and one context length.
- The adapted runs have three seeds; everything else is deterministic and
  was run once.
- LoRA rank and the step schedule were not tuned. A different schedule could
  change the picture on ETTh1.
- Covariates were numeric. Categorical covariates were not measured.
