# Four research questions on online adaptation

Date: 2026-12-10. Scope: four techniques that were on the roadmap as
research: LoRA whose rank adapts, what to do with the head at a drift,
Learning without Forgetting with a frozen teacher, and a drift signal from
calibration. Each was implemented in the experiment script by patching a
learner of the library, so that nothing entered the API before it was
measured.

Result: one of the four justified a change. Shrinking the head at a drift
recovers almost as fast as resetting it and costs a quarter as much after a
false alarm; it is now the opt-in drift action `"shrink_head"`. The other
three gave no gain over what the library already has and stay out of it.

| Technique | Outcome | In the API |
|---|---|---|
| Adaptive-rank LoRA | no gain beyond the spread between seeds | no |
| Handling the head at a drift | shrinking: +3.7 and +12.3 points on two streams, at most 0.9 lost on the others | `on_drift=(..., "shrink_head")`, off by default |
| Learning without Forgetting with a teacher | worse than a replay buffer of 32 instances | no |
| Drift signal from calibration | the same detections as the error signal | no |

## Common setup

- `amazon/chronos-t5-tiny`, LoRA rank 8 unless stated, learning rate 1e-3
  as in the [adaptation report](2026-12-09-foundation-adaptation.md), seeds
  1, 2 and 3. Numbers are means of the three seeds, with the lowest and
  highest in brackets where it matters.
- Windows of 64 values. The drifting streams are those of
  `foundation/bench.py` (3,000 windows, three waveform classes): abrupt
  (labels renamed at 1,500), gradual (the new labels take over between 1,350
  and 1,650), recurring (renamed between 1,000 and 2,000), incremental (each
  class turns into another waveform between 1,000 and 2,000).
- RTX 4060 and RTX 2070, torch 2.11.0+cu128, chronos-forecasting 3.0.0.
- `python docs/reports/foundation/bench_research.py DEVICE OUT.json [rank|plasticity|lwf|calibration]`;
  raw output in `foundation/results_research.json`.

## 1. LoRA whose rank adapts

**Problem.** The rank is one number for every layer, chosen in advance.
**Hypothesis.** Starting at rank 8 and keeping only the most important
components over the whole model (an average of 2 or 4 per layer, placed
where they matter) gives the accuracy of rank 8 with the parameters of rank
2 or 4.
**Method.** After 512 instances the components are ranked by the product of
the norms of their two vectors; the rest are set to zero and stay there.
**Baseline.** Fixed ranks 2, 4 and 8, and the head alone.
**Acceptance.** At equal parameters, better than the fixed rank by more
than the spread between seeds.

| | Four classes, no drift | Abrupt | Adapter parameters |
|---|---|---|---|
| Head only | 96.0 [95.4, 96.4] | 94.3 [93.5, 94.9] | 0 |
| Fixed rank 2 | 96.4 [95.9, 96.9] | 92.7 [91.9, 93.7] | 8,192 |
| Fixed rank 4 | 96.5 [96.1, 96.8] | 92.9 [92.6, 93.2] | 16,384 |
| Fixed rank 8 | 96.8 [96.4, 97.3] | 93.5 [92.8, 94.1] | 32,768 |
| Adaptive, 8 to an average of 2 | 96.4 [96.0, 96.7] | 94.1 [92.8, 94.9] | 8,192 |
| Adaptive, 8 to an average of 4 | 96.7 [96.1, 97.3] | 94.1 [93.7, 94.5] | 16,384 |

**Reading.** Without drift, adaptive equals fixed at the same size (96.4
against 96.4, 96.7 against 96.5), and the whole range from no adapter to
rank 8 is 0.8 points, the size of the spread between seeds. On the abrupt
stream the adaptive variants are 1.2 to 1.4 points above the fixed ranks,
but the head alone is higher than all of them: removing adapter weights
helps there because the adapters do not help. What the ranking does show is
where the adaptation happens: of the eight adapted matrices, the second
keeps 0 to 3 components in every run and the fifth keeps 3 to 8.
**Decision.** Not accepted. Time per run is the same (26 to 33 seconds).

## 2. The head at a drift

**Problem.** After a change of labels the head is confidently wrong, and
that is what makes recovery slow (see the
[Chronos-3 report](2026-12-10-foundation-chronos3.md)). Resetting it to
zero fixes that, but a detector also fires when nothing changed, and then a
reset throws away a good head.
**Hypothesis.** Multiplying the head by a factor below 1 removes the
confidence and keeps the answers: nearly the recovery of a reset, nearly no
cost after a false alarm.
**Baseline.** The default actions (the head is kept), and "reset_head".
**Acceptance.** At least 2 points gained on streams whose labels change,
and no stream, false alarms included, more than 1 point below the default.

Accuracy over the stream. The last column is a stream of four classes
without drift where a detector is made to fire every 500 instances.

| | Abrupt | Gradual | Recurring | Incremental | False alarms only |
|---|---|---|---|---|---|
| Keep the head (default) | 93.5 | 95.3 | 84.1 | 95.9 | 96.4 |
| Reset the head | 97.4 | 95.3 | 96.5 | 96.3 | 92.5 |
| Shrink to a half | 96.3 | 95.5 | 93.0 | 97.4 | 96.1 |
| Shrink to a tenth | 97.2 | 95.5 | 96.4 | 96.3 | 95.5 |

Recovery after the first change: accuracy over the next 300 instances, and
instances until the accuracy over the last 100 is back at 90 %.

| | Abrupt | | Recurring | |
|---|---|---|---|---|
| Keep the head | 50.1 % | 316 | 42.6 % | 283 |
| Reset the head | 86.4 % | 130 | 89.1 % | 120 |
| Shrink to a half | 75.3 % | 164 | 78.3 % | 158 |
| Shrink to a tenth | 84.8 % | 139 | 88.0 % | 125 |

**Reading.** Shrinking to a tenth is within 0.2 points of a reset on every
drifting stream and loses 0.9 points to six false alarms where a reset
loses 3.9. Shrinking to a half is the safest after false alarms (0.3
lost) and recovers less (93.0 on the recurring stream). Time is unchanged.
**Decision.** Accepted as an option: `on_drift=("clear_replay",
"shrink_head", "boost_learning_rate")`, with `head_shrink=0.1`. It is not a
default action: this was measured with one model on one family of streams,
and the defaults are what earlier reports were measured with.

## 3. Learning without Forgetting with a frozen teacher

**Problem.** Replay stores past instances; some uses cannot store data.
The library's distillation (`distill=`) also needs stored instances, with
the outputs the model gave for them.
**Hypothesis.** A frozen copy of the adapters taken at the end of a task,
applied to the new inputs, can hold the old classes' outputs in place with
no stored data.
**Method.** Classes 0 and 1 for 1,000 instances (task A), then classes 2
and 3 (task B). At the end of A the head and adapters are copied; during B
every step adds the squared difference between the current and the copied
outputs for classes 0 and 1 on the new inputs, with a weight.
**Baseline.** No replay; a reservoir of 32 instances; the same with
`distill=1.0`.
**Acceptance.** Without stored data, retain more of A than a reservoir of
32 while learning B to at least 95 %.

Accuracy on 300 held-out instances of each task after both.

| | Task A | Task B |
|---|---|---|
| No replay | 0.0 | 100.0 |
| Teacher, weight 1, no replay | 0.0 | 100.0 |
| Teacher, weight 10, no replay | 49.4 [45.0, 55.7] | 100.0 |
| Teacher, weight 100, no replay | 100.0 | 23.4 [13.7, 28.3] |
| Reservoir of 32 | 92.4 [86.7, 98.7] | 99.1 |
| Reservoir of 32 + distillation on stored outputs | 95.9 [92.3, 98.3] | 96.7 |
| Reservoir of 32 + teacher, weight 10 | 83.9 [51.7, 100.0] | 68.3 [51.0, 100.0] |

**Reading.** The teacher trades one task for the other: no weight keeps A
and learns B. On inputs of the new classes, holding the old classes'
outputs fixed says nothing about which of the four should win, so the
balance between old and new outputs is set by the weight alone. Together
with a reservoir it is unstable (one seed keeps A and loses B, another the
reverse). It also needs a second forward pass per step.
**Decision.** Not accepted. A reservoir of 32 instances, with or without
the existing distillation, is better on both tasks.

## 4. A drift signal from calibration

**Problem.** The error signal is 0 or 1; the confidence signal ignores the
label.
**Hypothesis.** The distance between the confidence in the answer and
whether it was right, |confidence − correct|, is a finer signal, and detects
a change earlier or with fewer false alarms.
**Baseline.** `signal="error"` and `signal="confidence"`, with ADWIN.
**Acceptance.** An earlier detection than the error signal on some stream,
with no more detections where nothing changes.

| | Abrupt: first detection | accuracy | New classes at 1,500: first detection | accuracy | No drift: detections |
|---|---|---|---|---|---|
| Error | 1,536 | 93.5 | 1,536 | 95.7 | 0 |
| Confidence | 1,760 | 89.2 | 1,600 | 94.7 | 0 |
| Calibration | 1,536 | 93.5 | 1,536 | 95.7 | 0 |

On the gradual stream (the change runs from 1,350 to 1,650) the first
detection is at 1,440 with the error signal, 1,440 to 1,472 with
calibration and 1,664 to 1,696 with confidence; accuracy 95.3, 95.2 and
92.2. On the incremental stream the three detect at 1,536 to 1,600 and are
within 0.2 points.

**Reading.** A model trained to near-zero loss is confident, so its
calibration error is almost the same number as its error, and the detector
fires at the same instance. The signal needs the label, like the error.
**Decision.** Not accepted: it is the error signal at a higher cost in
explanation.

## Limits

- One small model, synthetic streams, three seeds. The accepted option was
  not measured on real data or on other families; the Chronos-3 report
  measures a full reset on Chronos-3, not shrinking.
- The adaptive rank was pruned once, at a fixed moment. A schedule that
  prunes and regrows was not tried.
- The teacher was applied to the head outputs. Distilling intermediate
  features was not tried.
