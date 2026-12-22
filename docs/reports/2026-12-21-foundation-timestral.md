# Timestral (Mistral AI) next to the Chronos models

Date: 2026-12-21. Scope: Timestral, the time-series models that Mistral AI
released in October 2026 (5, 28, 123 and 209 M parameters), loaded through
`load_timestral` and put through benchmarks that the Chronos models had
already run, with nothing tuned for it.

Result: as a forecaster it was the best model we have measured on the
irregular sensor data (8 to 14 % below the best Chronos model with 28 and 209 M
parameters) and level with them on the hourly series. As an encoder for
classification it was behind them, by 3 to 11 points with LoRA.

## The model and how it is used

- Code: https://github.com/mistralai/timestral at commit `a534bdb`
  (Apache-2.0), installed from GitHub; it needs PyTorch, NumPy, safetensors
  and huggingface_hub. Weights: `mistralai/Timestral-5M` at `bdd20cfc`,
  `-28M` at `49b26409`, `-209M` at `9874d252`, under a "Modified MIT"
  licence which, as we read it, gives no rights to companies with a
  monthly revenue above 20 million dollars. Read it before using the
  weights in a company. The 123 M model was not run.
- A causal transformer over patches of 32 values with attention along time
  and across variables; it scales its input itself and takes missing
  values as such. It forecasts 21 quantiles (0.01 to 0.99).
- Forecasting: the package's `forecast`, one series at a time, frozen. The
  package has no training loss, so `OnlineForecaster` cannot adapt it.
- Embedding: the package has no call for it. `load_timestral` takes the
  states of the context patches from the transformer while it forecasts
  one patch, and averages them (192 numbers for the 5 M model). LoRA goes
  in its attention projections, `LoRA(target_modules=("wQKV", "wO"))`.
- Its joint handling of several variables and its covariates are not used
  here: each variable goes through on its own.

## Forecasting

Rolling origin, 24 steps ahead, context of 512, frozen models, 207 origins
(`bench_forecasting.py ... adapt`; the Chronos and TimesFM rows are from
[the forecasting report](2026-12-10-foundation-forecasting.md)). MASE,
lower is better; WQL in brackets.

| | ETTh1 OT | Synthetic, period changes |
|---|---|---|
| Chronos-Bolt tiny | 2.292 (0.0778) | 2.043 (0.0543) |
| Chronos-2 small | 2.251 (0.0759) | 0.616 (0.0168) |
| Chronos-3 tiny | 2.255 (0.0769) | 0.648 (0.0171) |
| TimesFM 2.5 (199 M) | 2.272 (0.0780) | 0.784 (0.0207) |
| Timestral 5 M | 2.246 (0.0762) | 0.681 (0.0183) |
| Timestral 28 M | 2.231 (0.0750) | 0.625 (0.0166) |
| Timestral 209 M | 2.224 (0.0747) | 0.593 (0.0156) |

On the hourly series every model but Chronos-Bolt is within 2.2 % of the
others; Timestral is first by that margin. Time for the series: 4 to 5
seconds for the 5 and 28 M models and 10 for the 209 M one, as the Chronos
models (3 to 9), on an RTX 4060.

Readings that are irregular at their source (four motes of the Intel Lab
data, forecasts of the next two hours scored on half-hour means, mean
absolute error in degrees; `bench_source_irregular.py`; missing steps are
forward-filled for Timestral, since a custom model does not get the
library's mask, and masked for Chronos):

| | Grid of 2 minutes | 5 minutes | 15 minutes |
|---|---|---|---|
| Last reading | 1.009 | 1.040 | 1.038 |
| Chronos-Bolt tiny | 0.975 | 0.829 | 0.949 |
| Chronos-2 small | 0.937 | 0.827 | 0.843 |
| Chronos-3 tiny | 0.862 | 0.830 | 0.807 |
| Timestral 5 M | 0.853 | 0.815 | 0.744 |
| Timestral 28 M | 0.845 | 0.759 | 0.715 |
| Timestral 209 M | 0.827 | 0.708 | 0.699 |

Here Timestral is ahead on every grid, and more with size: the 209 M model
is 14 % below the best Chronos model on the 5-minute grid and 13 % on the
15-minute one. The 5 M model, about a fifth of the size of Chronos-2 small
and Chronos-3 tiny, is level with them at 5 minutes and 8 % below at 15.

## Classification

PAMAP2 (`bench_statistics.py`; six accelerometer variables, 12 classes,
5,000 windows, two seeds; accuracy):

| | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny | Timestral 5 M | Timestral 28 M |
|---|---|---|---|---|---|
| Frozen, random forest | 72.8 | 72.4 | 78.7 | 67.3 | 71.3 |
| Frozen, `statistics=8` | 82.0 | 78.4 | 83.1 | 83.0 | 80.9 |
| LoRA | 78.1 | 78.6 | 86.5 | 71.8 | 74.8 |
| LoRA, `statistics=8` | 85.5 | 85.2 | 86.9 | 83.0 | 84.4 |

Two UEA datasets, LoRA rank 8, every variable on its own
(`bench_timestral.py`; the Chronos columns are from
`results_variates_more.json`, same series and order):

| | Chronos-Bolt tiny | Chronos-2 small | Chronos-3 tiny | Timestral 5 M | Timestral 28 M |
|---|---|---|---|---|---|
| LSST | 56.6 | 58.0 | 62.1 | 47.0 | 48.2 |
| WalkingSittingStanding | 86.0 | 86.6 | 88.4 | 75.3 | 78.7 |

- With LoRA, Timestral is 3 to 7 points behind Chronos-Bolt and Chronos-2
  on PAMAP2 and 7 to 11 behind on the UEA datasets; further behind
  Chronos-3.
- `statistics=8` closes most of the gap on PAMAP2, as it did for the
  Chronos models: what the statistics carry there does not depend on the
  model.
- Time per run on PAMAP2: 67 to 109 seconds with LoRA (the Chronos
  models: 30 to 91) and 78 to 124 frozen (55 to 129).
- A reason we can name but did not test: the embedding is the mean of the
  states of a causal model built to forecast from its last tokens, taken
  through a hook; windows of 36 to 256 values are 2 to 8 patches. Another
  pooling (the last patch, the forecast token) was not tried.

## Limits

- One run per forecasting cell, two seeds for classification, no setting
  tuned. Timestral's 123 M model, its joint multivariate mode and its
  covariates were not measured.
- Forecast adaptation could not be measured: no training loss.
- The comparison on irregular data mixes two treatments of missing steps
  (forward filling for Timestral, masks for Chronos).
- Chronos models here are the small ones (up to 28 M parameters); the
  209 M Timestral has no Chronos of its size beside it.

Raw output: `foundation/results_timestral_forecasting.json`,
`results_timestral_irregular.json`, `results_timestral_statistics.json`,
`results_timestral_uea.json`. RTX 4060 (forecasting) and RTX 2070
(classification), torch 2.11.0+cu128.
