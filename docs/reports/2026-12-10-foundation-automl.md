# AutoML for foundation models against its own candidates

Date: 2026-12-10. Scope: `FoundationAutoML` choosing among six
configurations on the stream, compared with each of the six run alone.
Guide: [foundation-automl.md](../foundation-automl.md).

Result: the selector is not better than the best fixed configuration on any
stream, and it is 6 to 30 points better than the worst. On the two real
datasets it ends within 1 point (ECG5000) and 6 points (ElectricDevices) of
the best. On a stream with an abrupt drift, one pass over the candidates
chooses before the drift and is stuck with a choice that the drift makes
poor (80.7 %, below the average of the candidates); trying the losers again
(`cycles=None`) brings it to 89.6 % for about twice the selection time.

## Setup

- Six candidates, in this order: Chronos-Bolt tiny with a Hoeffding tree;
  Chronos-T5 tiny with an Adaptive Random Forest of 10 trees; Chronos-T5
  tiny with a trainable linear head; Chronos-T5 tiny with LoRA rank 8 and a
  drift detector (ADWIN, default actions); Chronos-Bolt tiny with LoRA rank
  4 and no replay; Chronos-3 tiny with LoRA rank 8, a drift detector and
  the "reset_head" action. All other settings at their defaults.
- Streams of 3,000 windows: the abrupt and the recurring stream of
  `foundation/bench.py` (seeds 1 to 3; labels renamed at 1,500, or between
  1,000 and 2,000), and 3,000 shuffled instances of ECG5000 and of
  ElectricDevices from the UCR archive (one run each).
- Test-then-train, instance by instance. `grace_period=256`, `warm_start=256`.
- RTX 2070, torch 2.11.0+cu128, chronos-forecasting 3.0.0.
  `python docs/reports/foundation/bench_automl.py cuda:1 out.json`; raw
  output, with the history of every selection, in
  `foundation/results_automl.json`.

## Accuracy

Percent of the 3,000 instances predicted correctly (synthetic streams: mean
of three seeds).

| | Abrupt | Recurring | ECG5000 | ElectricDevices |
|---|---|---|---|---|
| Bolt tiny + Hoeffding tree | 70.7 | 62.4 | 83.8 | 59.9 |
| T5 tiny + random forest | 98.2 | 96.9 | 90.6 | 63.8 |
| T5 tiny, linear head | 81.0 | 81.8 | 91.0 | 68.9 |
| T5 tiny, LoRA, drift-aware | 92.6 | 80.7 | 91.1 | 68.6 |
| Bolt tiny, LoRA, no replay | 63.0 | 57.9 | 92.7 | 66.1 |
| Chronos-3 tiny, LoRA, drift-aware, reset head | 97.6 | 96.1 | 92.9 | 72.0 |
| Average of the six | 83.9 | 79.3 | 90.4 | 66.6 |
| **AutoML, one pass, no budget** | 80.7 | 88.1 | 92.0 | 66.0 |
| AutoML, at most 3 candidates | 80.7 | 81.5 | 91.5 | 59.9 |
| AutoML, 20 s for challengers | 80.7 | 88.1 | 92.0 | 66.0 |
| AutoML, 40 MB of weights | 70.7 | 62.4 | 83.8 | 59.9 |
| **AutoML, cycling** (`cycles=None`) | 89.6 | 88.1 | 92.0 | 66.0 |
| AutoML, cycling, 60 s for challengers | 89.6 | 88.1 | 92.0 | 66.0 |

Accuracy on the last 1,000 instances, where the selection is over or well
advanced: abrupt 81.0 (one pass) and 99.8 (cycling); recurring 95.9; ECG5000
94.1 (the best fixed candidate has 93.5); ElectricDevices 73.0 (best 80.9).

## What was chosen, and what it cost

| | Abrupt | Recurring | ECG5000 | ElectricDevices |
|---|---|---|---|---|
| Chosen, one pass | T5 linear head | Chronos-3 | Chronos-3 | Bolt LoRA |
| Chosen, cycling | Chronos-3 (seed 1), T5 LoRA drift-aware (seeds 2, 3) | Chronos-3 | Chronos-3 | Bolt LoRA |
| Seconds, the chosen candidate alone | 23 | 43 | 39 | 14 |
| Seconds, one pass: challengers + incumbents | 23 + 22 | 15 + 31 | 12 + 25 | 12 + 13 |
| Seconds, cycling: challengers + incumbents | 57 + 27 | 32 + 31 | 25 + 25 | 29 + 13 |

So one pass over six candidates costs about as much again as running one
candidate, and cycling for the whole stream two to three times as much.

## Reading

- **Abrupt drift.** In one pass the whole selection is over by instance
  1,536, before the drift shows. Three candidates score 100 % on the stable
  part; a tie keeps the incumbent, here the linear head without drift
  handling, which then never recovers well (81 %). The random forest, the
  best candidate of this stream, had been replaced by 99.2 % against 100 %
  over 256 instances. With `cycles=None` the losers are tried again after
  the drift and a drift-aware candidate takes over.
- **Recurring drift.** The first change falls inside the selection, so
  candidates that handle it win: Chronos-3 with a head reset is chosen in
  all three seeds.
- **Real data.** On ECG5000 the selector reaches the best candidate and
  loses under 1 point on the way. On ElectricDevices it keeps Chronos-Bolt
  with LoRA: Chronos-3, the best over the whole stream (72.0 %), lost its
  comparison of 256 instances, because it starts more slowly.
- **Budgets do what they say.** With 40 MB only the first candidate fits
  and the result is that candidate's. With 3 candidates the result is the
  best of the first three at the time they were compared. The 20-second
  budget stopped the last challenger on the abrupt stream only (20 s spent
  against 23 s without a budget); elsewhere the selection needed less. The
  60-second budget was never reached in a stream of this length.

## Limits of these measurements

- The comparison is one against one over 256 instances. A candidate that is
  better in the long run but slower to start can lose (ElectricDevices),
  and near-ties are decided by a handful of instances (the forest).
- Streams of 3,000 instances: with six candidates the selection takes half
  the stream. On a longer stream its cost would weigh less.
- The real datasets were run once.
- The memory budget counts pretrained weights only.
