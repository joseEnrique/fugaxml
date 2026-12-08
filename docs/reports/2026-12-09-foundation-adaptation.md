# Foundation models: online LoRA, replay and drift-aware adaptation

2026-12-09. Code: `python/fugaxml/foundation/{continual,adapters,replay}.py`.
Script and raw results: `docs/reports/foundation/bench_adapt.py`,
`results_adapt.json`. Guide: `docs/foundation.md`. Earlier report (frozen
encoder): `2026-12-08-foundation.md`.

## Summary

- Training works as designed: only the head and the LoRA adapters change
  (33,539 trainable parameters against 8.4 million frozen ones;
  the head alone has 771).
- With a drift detector that clears the replay buffer and raises the learning
  rate, continuous LoRA adaptation is the best of the trained strategies on
  all four streams (87.5 to 96.6 % accuracy).
- It does not beat the cheaper strategy of the earlier report. A frozen
  encoder with an Adaptive Random Forest on top reaches 96.6 to 99.0 % on the
  same streams with no training of the encoder. On these streams, adapting
  the encoder is not worth its cost.
- Replay has two faces. When labels change meaning (concept drift), replaying
  the old concept slows recovery: LoRA with replay is worse than LoRA without
  it on three of the four streams. When a new task arrives and the old one
  stays valid, replay is what prevents forgetting: 100 points of forgetting
  without it, 3 with a reservoir of 1,024.
- Updating only around detected drifts ("drift-triggered", "hybrid") does
  a fifth to a third of the optimisation steps, and loses 3 to 14 points of
  accuracy against continuous updating.

One seed and one run per figure. PyTorch backend, 4 threads, CPU, model
`amazon/chronos-t5-tiny`.

## Setup

Streams are those of the earlier report: 3,000 windows of 64 values, three
waveform classes, four kinds of drift. Every learner starts from a freshly
loaded model and is evaluated test-then-train; it predicts each window
before its label is used.

- 3: linear head only, no replay.
- 4: LoRA (rank 8, alpha 16, on the query and value layers), no replay.
- 5: the same with a reservoir replay of 1,024 instances, one replayed
  instance per new one.
- 6a to 6c: 5 plus an ADWIN detector on the prediction error. On a detection
  the replay buffer is cleared and the learning rates are multiplied by 5 for
  256 instances. 6a steps on every microbatch, 6b only in the first 256
  instances and for 256 after each detection, 6c every 256 instances plus
  that window.

All use microbatches of 32, head learning rate 0.2 (the default) and adapter
learning rate 1e-3 (the default is 1e-4). The head rate was chosen, and 1e-3
preferred over 1e-4, on an abrupt stream generated with another seed (7);
the streams below use seed 1. The drift actions were chosen after seeing, in
that same search, that replay blocked recovery.

Strategies 1 and 2 of the brief (classical model on raw windows, static head)
are in the earlier report.

## Accuracy on drifting streams (%)

### Abrupt drift

| Strategy | Accuracy | 300 after each change | Last 500 | Steps | Detections | Step cost, ms per instance |
|---|---|---|---|---|---|---|
| (Milestone 2) frozen encoder + Adaptive Random Forest | 98.2 | 87.3 | 99.8 | | | |
| 3. frozen encoder + online linear head | 87.5 | 15.3 | 99.0 | 94 |  | 4.4 |
| 4. online LoRA | 87.6 | 10.3 | 99.8 | 94 |  | 9.7 |
| 5. online LoRA + reservoir replay | 80.3 | 12.7 | 86.4 | 94 |  | 18.9 |
| 6a. drift-aware LoRA, continuous | 93.5 | 53.7 | 100.0 | 94 | 2 | 18.7 |
| 6b. drift-aware LoRA, drift-triggered | 80.2 | 55.3 | 69.2 | 18 | 2 | 3.4 |
| 6c. drift-aware LoRA, hybrid | 82.0 | 55.7 | 95.4 | 20 | 2 | 3.6 |

### Gradual drift

| Strategy | Accuracy | 300 after each change | Last 500 | Steps | Detections | Step cost, ms per instance |
|---|---|---|---|---|---|---|
| (Milestone 2) frozen encoder + Adaptive Random Forest | 96.6 | 99.3 | 99.8 | | | |
| 3. frozen encoder + online linear head | 90.9 | 71.3 | 99.4 | 94 |  | 4.3 |
| 4. online LoRA | 92.8 | 80.7 | 100.0 | 94 |  | 9.5 |
| 5. online LoRA + reservoir replay | 82.5 | 74.0 | 88.6 | 94 |  | 18.9 |
| 6a. drift-aware LoRA, continuous | 93.8 | 86.7 | 100.0 | 94 | 4 | 18.5 |
| 6b. drift-aware LoRA, drift-triggered | 87.7 | 81.0 | 82.2 | 19 | 3 | 3.3 |
| 6c. drift-aware LoRA, hybrid | 90.6 | 96.0 | 99.4 | 22 | 4 | 4.0 |

### Recurring drift

| Strategy | Accuracy | 300 after each change | Last 500 | Steps | Detections | Step cost, ms per instance |
|---|---|---|---|---|---|---|
| (Milestone 2) frozen encoder + Adaptive Random Forest | 96.7 | 86.5 | 100.0 | | | |
| 3. frozen encoder + online linear head | 72.4 | 4.5 | 88.0 | 94 |  | 4.3 |
| 4. online LoRA | 73.8 | 7.2 | 90.0 | 94 |  | 9.4 |
| 5. online LoRA + reservoir replay | 78.2 | 27.7 | 92.8 | 94 |  | 18.8 |
| 6a. drift-aware LoRA, continuous | 87.5 | 48.8 | 99.8 | 94 | 4 | 18.1 |
| 6b. drift-aware LoRA, drift-triggered | 79.3 | 49.8 | 63.6 | 28 | 4 | 5.2 |
| 6c. drift-aware LoRA, hybrid | 73.9 | 44.5 | 59.0 | 29 | 4 | 5.3 |

### Incremental drift

| Strategy | Accuracy | 300 after each change | Last 500 | Steps | Detections | Step cost, ms per instance |
|---|---|---|---|---|---|---|
| (Milestone 2) frozen encoder + Adaptive Random Forest | 99.0 | 99.7 | 99.6 | | | |
| 3. frozen encoder + online linear head | 86.4 | 84.7 | 98.8 | 94 |  | 4.3 |
| 4. online LoRA | 87.9 | 87.0 | 99.6 | 94 |  | 9.4 |
| 5. online LoRA + reservoir replay | 81.7 | 78.7 | 85.0 | 94 |  | 19.1 |
| 6a. drift-aware LoRA, continuous | 96.6 | 99.7 | 100.0 | 94 | 4 | 18.4 |
| 6b. drift-aware LoRA, drift-triggered | 90.6 | 93.7 | 91.8 | 28 | 4 | 5.2 |
| 6c. drift-aware LoRA, hybrid | 90.3 | 98.7 | 99.2 | 30 | 4 | 5.5 |

"Steps" are optimisation steps; "step cost" is the time spent in them divided
by the number of instances. A prediction costs 7.3 to 7.9 ms in every case
(one forward pass, one window at a time).

What the tables show:

- Without a detector (3, 4, 5) recovery after an abrupt change is slow: 10 to
  15 % in the 300 instances after it, because the head must unlearn. LoRA adds
  little over the head alone (4 against 3).
- The recurring stream is the hardest for every trained strategy, and there
  the periodic policies end badly (59 to 64 % in the last 500 instances):
  between detections they update too rarely to follow the second change.
- ADWIN fired 2 to 4 times per stream for 1 or 2 real changes. The extra
  detections cost a cleared buffer each; their effect was not isolated.

## Forgetting

Task A (sine against sawtooth, 1,000 windows), then task B (square against
triangle, 1,000 windows) with no A window during B. Accuracy on 300 held-out
windows of A is measured after A and again after B; the difference is the
forgetting. One head with four outputs; no drift detector.

| Learner | A after A | A after B | Forgetting | B after B |
|---|---|---|---|---|
| linear head, no replay | 100.0 | 0.0 | 100.0 | 100.0 |
| linear head + reservoir replay (1024) | 100.0 | 87.3 | 12.7 | 99.3 |
| LoRA, no replay | 100.0 | 0.0 | 100.0 | 100.0 |
| LoRA + reservoir replay (1024) | 100.0 | 97.0 | 3.0 | 99.7 |
| LoRA + class-balanced replay (1024) | 100.0 | 95.3 | 4.7 | 99.7 |
| LoRA + reservoir replay (128) | 100.0 | 95.3 | 4.7 | 99.7 |

Without replay the learner forgets task A completely, with or without LoRA.
A reservoir of 128 instances is already enough to keep 95 % here. The
class-balanced buffer did not improve on the reservoir in this setting, where
the classes are balanced within each task.

## Limits of these measurements

- Synthetic streams, one seed, one run; differences of a few points are not
  established.
- The streams were designed around what the pretrained encoder already
  represents well (waveform shape), which favours keeping it frozen. A task
  the frozen embedding cannot separate was not tested, and that is where
  adapting the encoder would be expected to help.
- Forward and backward transfer, other models, GPU and real data were not
  measured.

## Reproduce

```
pip install "fugaxml[foundation]"
python docs/reports/foundation/bench_adapt.py --tune   # the learning-rate search
python docs/reports/foundation/bench_adapt.py
```
