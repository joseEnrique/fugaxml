# What to do with the head at a drift, on real series

Date: 2026-12-11. Scope: the actions `"reset_head"` and `"shrink_head"` of
`DriftAwareFoundationLearner` against its default, which keeps the head,
on real series and four model families. It follows the
[research report](2026-12-10-foundation-research.md), where shrinking was
measured on one model and synthetic streams.

Result: when the labels are renamed, resetting the head or shrinking it to
a tenth beats keeping it for all four families on all three datasets but
one case: 2.6 and 2.9 points more accuracy over the stream on average, and
70 against 48 % in the 500 series after the change. Shrinking to a tenth
and resetting are equal within noise (0.3 points on average). The reason
shrinking was added, that it costs less than a reset when the detector
fires without a change, could not be checked here: on the unchanged
streams the detector never fired.

## Setup

- ECG5000, ElectricDevices and FordA (UCR archive), 5,000 shuffled series
  each, as in the [real-data report](2026-12-09-foundation-real-data.md).
  "Stationary" is that stream; in "label swap" class k is labelled k + 1
  from series 2,500 on.
- `DriftAwareFoundationLearner` with ADWIN on the error, policy
  "continuous", LoRA rank 8, default rates. Variants of `on_drift`:
  `("clear_replay", "boost_learning_rate")` (the default, keeps the head),
  the same with `"reset_head"`, and with `"shrink_head"` at
  `head_shrink=0.1` and `0.5`.
- Seeds 1 and 2 (order of the stream and learner); means of the two.
- Chronos-T5 tiny and Chronos-Bolt tiny on an RTX 2070, Chronos-2 small and
  Chronos-3 tiny on an RTX 4060; torch 2.11.0+cu128.
  `python docs/reports/foundation/bench_shrink_real.py DEVICE OUT.json [model ...]`;
  raw output in `foundation/results_shrink_real.json`.

## Stationary streams

No detection in any of the 24 runs (three datasets, four models, two
seeds), so the four variants are the same run. Accuracy, for reference:
ECG5000 92.2 to 93.9 %, ElectricDevices 70.8 to 75.4 %, FordA 80.9 to
88.8 %.

## Label swap: accuracy over the whole stream (percent)

| Dataset | Model | Keep (default) | Reset | Shrink to 0.1 | Shrink to 0.5 |
|---|---|---|---|---|---|
| ECG5000 | Chronos-T5 tiny | 88.4 | 89.9 | 90.0 | 90.3 |
| ECG5000 | Chronos-Bolt tiny | 88.4 | 92.4 | 92.5 | 92.0 |
| ECG5000 | Chronos-2 small | 89.9 | 92.5 | 92.6 | 91.9 |
| ECG5000 | Chronos-3 tiny | 91.0 | 92.9 | 92.9 | 92.2 |
| ElectricDevices | Chronos-T5 tiny | 62.6 | 66.6 | 66.2 | 66.2 |
| ElectricDevices | Chronos-Bolt tiny | 63.0 | 64.8 | 65.9 | 65.3 |
| ElectricDevices | Chronos-2 small | 68.9 | 68.2 | 69.1 | 71.2 |
| ElectricDevices | Chronos-3 tiny | 69.5 | 70.7 | 70.9 | 71.0 |
| FordA | Chronos-T5 tiny | 70.9 | 76.0 | 75.5 | 75.3 |
| FordA | Chronos-Bolt tiny | 78.3 | 85.2 | 85.8 | 85.2 |
| FordA | Chronos-2 small | 86.0 | 87.5 | 88.1 | 87.1 |
| FordA | Chronos-3 tiny | 85.2 | 86.8 | 87.0 | 86.4 |
| Mean | | 78.5 | 81.1 | 81.4 | 81.2 |

## Label swap: accuracy in the 500 series after the change

| Dataset | Model | Keep (default) | Reset | Shrink to 0.1 | Shrink to 0.5 |
|---|---|---|---|---|---|
| ECG5000 | Chronos-T5 tiny | 60.9 | 74.8 | 75.6 | 75.8 |
| ECG5000 | Chronos-Bolt tiny | 46.0 | 85.9 | 84.6 | 77.6 |
| ECG5000 | Chronos-2 small | 60.2 | 86.5 | 86.3 | 81.0 |
| ECG5000 | Chronos-3 tiny | 69.5 | 85.3 | 86.1 | 81.0 |
| ElectricDevices | Chronos-T5 tiny | 31.1 | 49.7 | 48.4 | 46.2 |
| ElectricDevices | Chronos-Bolt tiny | 31.8 | 47.1 | 51.3 | 45.1 |
| ElectricDevices | Chronos-2 small | 40.0 | 53.9 | 55.4 | 57.8 |
| ElectricDevices | Chronos-3 tiny | 44.2 | 58.9 | 59.3 | 57.1 |
| FordA | Chronos-T5 tiny | 40.7 | 64.7 | 61.4 | 59.5 |
| FordA | Chronos-Bolt tiny | 25.2 | 67.0 | 71.3 | 66.2 |
| FordA | Chronos-2 small | 64.8 | 82.7 | 84.5 | 78.1 |
| FordA | Chronos-3 tiny | 62.2 | 85.1 | 84.0 | 76.3 |
| Mean | | 48.1 | 70.1 | 70.7 | 66.8 |

Detections per run, mean over the 24 runs: 2.5 keeping the head, 1.1 with
a reset, 1.2 shrinking to a tenth, 1.8 shrinking to a half. A head that is
kept goes on making the old mistakes, so the detector fires again.

## Reading

- Against keeping the head: a reset is better in 11 cases of 12 (-0.7 to
  +7.0 points, mean 2.6), shrinking to a tenth in 12 of 12 (+0.2 to +7.5,
  mean 2.9), shrinking to a half in 12 of 12 (+1.1 to +6.9, mean 2.7).
- Shrinking to a tenth against a reset: -0.5 to +1.1 points, mean 0.3,
  ahead in 10 cases of 12. With two seeds that is not a difference.
- Shrinking to a half recovers more slowly (66.8 against 70.7 % in the 500
  series after the change).
- The default was not changed. A label swap is the kind of change where
  the old head is wrong about everything; where only the inputs move, a
  head that is kept is still right, and that case was not measured here.
  For streams where the meaning of the labels can change, add
  `"shrink_head"` or `"reset_head"` to `on_drift`.

## Limits

- One kind of change (labels renamed), abrupt, once per stream.
- Two seeds; the smallest model of each family; nothing tuned.
- No false alarm occurred, so the cost of each action at a false alarm
  rests on the synthetic measurement of the research report alone.
