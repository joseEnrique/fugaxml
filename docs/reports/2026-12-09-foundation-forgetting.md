# Forgetting mitigation and drift actions

Date: 2026-12-09. Scope: the pieces added to continual adaptation after the
[adaptation report](2026-12-09-foundation-adaptation.md): prioritised replay,
distillation, Elastic Weight Consolidation (EWC), one set of adapter weights
per concept with switching, and a drift signal computed from the embeddings.

Result: switching adapters and distillation do what they are for, on
synthetic streams and on real series. The embedding signal detects a change
in the inputs without labels on most streams, not all. Prioritised
replay made forgetting worse here, and EWC had no effect at all.

## Setup

`amazon/chronos-t5-tiny`, torch backend, RTX 4060, LoRA rank 8 with learning
rate 1e-3 and microbatches of 32 (the settings of the adaptation report),
seeds 1 to 3; every figure is the mean ± standard deviation over the seeds.
Nothing was tuned: the weights of distillation and EWC are the first values
tried. `python docs/reports/foundation/bench_forgetting.py`, raw output in
`foundation/results_forgetting.json`.

## Forgetting

Task A (1,000 windows, sine against sawtooth), then task B (1,000 windows,
square against triangle) with no instance of A. Accuracy on 300 held-out
windows of each task after B, in percent. Every strategy has 100 % on A
before B starts.

| Strategy | Task A after task B | Task B after task B |
|---|---|---|
| No replay | 0.0 ± 0.0 | 100.0 ± 0.0 |
| EWC 100, no replay | 0.0 ± 0.0 | 100.0 ± 0.0 |
| EWC 10,000, no replay | 0.0 ± 0.0 | 100.0 ± 0.0 |
| Reservoir of 32 | 93.1 ± 4.5 | 99.0 ± 0.5 |
| Prioritised, 32 | 91.3 ± 4.2 | 99.1 ± 0.6 |
| Reservoir of 32 + distillation | 95.6 ± 1.6 | 96.7 ± 2.4 |
| Reservoir of 32 + EWC 100 | 93.1 ± 4.5 | 99.0 ± 0.5 |
| Reservoir of 128 | 96.9 ± 2.6 | 98.1 ± 1.0 |
| Prioritised, 128 | 87.8 ± 8.1 | 98.2 ± 2.1 |
| Reservoir of 128 + distillation | 99.7 ± 0.3 | 97.3 ± 0.7 |

- Distillation (the buffer also stores the outputs the model gave, and the
  model is pulled towards them) raises what is kept of task A and lowers its
  spread between seeds, at a cost of 1 to 2 points on task B.
- Prioritised replay keeps less of task A than a plain reservoir of the same
  size. During task B the instances of A that are still predicted well have a
  low loss, so they are replayed less, which is the opposite of what
  protecting them needs.
- EWC changes nothing, alone or with replay: the rows with it equal the rows
  without it. After task A the loss on A is close to zero, so the gradients
  from which the importance of each weight is estimated are close to zero
  too, and the penalty has no weight. The unit test, where the first task is
  not learned to zero loss, does show the weights being held.

## A concept that returns

The recurring stream of the transfer report: 3,000 windows, the labels are
swapped at 1,000 and swapped back at 2,000.

| On drift | Whole stream | 300 instances after the first change | 300 instances after the concept returns | Detections | Switches |
|---|---|---|---|---|---|
| Clear replay, boost learning rate (default) | 87.3 ± 1.1 | 50.4 ± 2.3 | 48.8 ± 1.6 | 4, 4, 4 | 0, 0, 0 |
| The same, with "switch_adapter" first | 91.2 ± 0.7 | 50.4 ± 2.3 | 85.9 ± 1.0 | 4, 4, 4 | 2, 2, 2 |

With "switch_adapter", every detection stores the current head and adapter
weights and tries the stored sets on the newest 32 instances. At the two
detections after instance 2,000 a stored set fitted better and was loaded,
in every seed; at the first change there was nothing to switch to, so that
column is unchanged. The stored weights of the first concept are those at
the moment the first change was detected, after one step on the new concept,
which is why recovery is not complete.

## Drift signal from the embeddings

1,500 windows of sine and sawtooth, then 1,500 of square and triangle: the
inputs change at instance 1,500. Head-only learner. With the true classes
the change is also visible in the errors; with labels drawn at random the
errors carry no information, and only the inputs can reveal it.

| Labels | Signal | Detections per seed | First detection per seed | Accuracy |
|---|---|---|---|---|
| true classes | error | 2, 2, 1 | 1536, 1536, 1536 | 97.4 ± 0.1 |
| true classes | confidence | 2, 2, 1 | 1568, 1600, 1568 | 96.3 ± 0.4 |
| true classes | embedding | 4, 5, 4 | 1600, 1600, 1568 | 96.0 ± 0.5 |
| random labels | error | 0, 0, 0 | none, none, none | 25.4 ± 0.2 |
| random labels | confidence | 0, 0, 4 | none, none, 928 | 25.4 ± 0.2 |
| random labels | embedding | 4, 5, 4 | 1600, 1600, 1568 | 24.8 ± 0.4 |

The embedding signal is the distance of each instance's embedding from the
mean embedding so far. It fired 68 to 100 instances after the change in every
run, with and without useful labels, and never before it. The error signal is
faster when labels are informative and blind when they are not. The
confidence signal is unreliable without informative labels (four detections
in one seed, two of them before the change, none in the others).

The embedding signal sees changes in the inputs only. On the incremental
stream of the transfer report, where each class turns into another waveform
and the mixture of inputs stays the same, it does not fire.

## Real data

The same three questions on UCR series (the datasets of the
[real-data report](2026-12-09-foundation-real-data.md)), same model and
settings, seeds 1 to 3. `python docs/reports/foundation/bench_real_forgetting.py`,
raw output in `foundation/results_real_forgetting.json`. Result: distillation
and switching adapters help on every dataset; the embedding signal works on
two datasets of three.

### Forgetting

The datasets with four classes or more. The classes are dealt into two
groups; task A is 1,500 series of the first group, task B 1,500 of the
second, and 300 more of each are held out.

| Dataset | Strategy | Task A after task B | Task B after task B |
|---|---|---|---|
| ECG5000 | No replay | 0.0 ± 0.0 | 95.9 ± 1.7 |
| ECG5000 | Reservoir of 32 | 80.4 ± 2.3 | 95.4 ± 1.5 |
| ECG5000 | Reservoir of 32 + distillation | 92.2 ± 0.4 | 92.6 ± 0.6 |
| ECG5000 | Reservoir of 128 | 87.1 ± 3.9 | 95.0 ± 1.4 |
| ECG5000 | Reservoir of 128 + distillation | 93.2 ± 0.3 | 91.7 ± 2.2 |
| ElectricDevices | No replay | 0.0 ± 0.0 | 90.8 ± 2.5 |
| ElectricDevices | Reservoir of 32 | 35.1 ± 5.8 | 87.9 ± 3.4 |
| ElectricDevices | Reservoir of 32 + distillation | 50.7 ± 3.8 | 84.6 ± 4.0 |
| ElectricDevices | Reservoir of 128 | 44.6 ± 6.1 | 89.3 ± 2.7 |
| ElectricDevices | Reservoir of 128 + distillation | 65.7 ± 1.8 | 81.0 ± 2.4 |
| Crop | No replay | 0.0 ± 0.0 | 72.6 ± 2.5 |
| Crop | Reservoir of 32 | 10.8 ± 5.9 | 72.3 ± 2.2 |
| Crop | Reservoir of 32 + distillation | 22.8 ± 8.3 | 66.7 ± 3.8 |
| Crop | Reservoir of 128 | 32.7 ± 4.2 | 69.8 ± 1.4 |
| Crop | Reservoir of 128 + distillation | 48.0 ± 6.5 | 63.3 ± 2.3 |

Distillation raises what is kept of task A on the three datasets, by 6 to 21
points, and lowers task B by 1 to 8. Unlike on the synthetic tasks, a lot is
still forgotten on ElectricDevices and Crop: a buffer of 128 is small for 7
and 24 classes.

### A concept that returns

3,000 shuffled series; class k is labelled k + 1 from instance 1,000 to
2,000, and the original labels return after that. Accuracy over 300
instances, in percent.

| Dataset | Before the first change | After the return, default actions | After the return, with "switch_adapter" | Whole stream, default | Whole stream, with "switch_adapter" |
|---|---|---|---|---|---|
| ECG5000 | 92.6 ± 0.4 | 44.3 ± 8.4 | 62.7 ± 4.5 | 81.1 ± 1.3 | 83.7 ± 0.7 |
| ElectricDevices | 68.9 ± 3.5 | 29.1 ± 2.0 | 43.1 ± 4.8 | 51.9 ± 1.4 | 54.9 ± 1.6 |
| FordA | 76.8 ± 4.3 | 37.0 ± 3.1 | 44.0 ± 3.1 | 61.8 ± 1.8 | 64.1 ± 2.4 |
| Wafer | 98.3 ± 0.7 | 62.6 ± 4.2 | 81.1 ± 0.3 | 84.5 ± 2.7 | 88.0 ± 1.6 |
| Crop | 49.7 ± 1.8 | 12.1 ± 1.2 | 20.7 ± 1.6 | 34.7 ± 0.5 | 36.0 ± 0.3 |

With "switch_adapter" a stored set of weights was loaded after the return in
every run, and the 300 instances after it improve by 7 to 19 points on every
dataset. It stays below the accuracy before the first change, for the reason
given above.

### Drift signal from the embeddings

The stream is task A followed by task B: the inputs change at instance 1,500.
First detection in each seed.

| Dataset | Labels | error | confidence | embedding |
|---|---|---|---|---|
| ECG5000 | true classes | 1536, 1536, 1536 | 1568, 1600, 608 | 1696, 1696, 1696 |
| ECG5000 | random labels | none, none, none | none, 864, 832 | 1696, 1696, 1696 |
| ElectricDevices | true classes | 1536, 1536, 1536 | none, none, none | 1696, 1664, 1696 |
| ElectricDevices | random labels | none, none, none | none, 1824, none | 1696, 1664, 1696 |
| Crop | true classes | 1536, 1536, 1536 | 1792, 1792, 1824 | none, none, none |
| Crop | random labels | none, none, none | 1696, 2304, none | none, none, none |

On ECG5000 and ElectricDevices the embedding signal fires about 170 to 200
instances after the change in every seed, with and without useful labels,
and never before. On Crop it never fires: the two groups of 12 classes do
not differ enough in their mean embedding. The confidence signal fires
before the change in some runs.

## Limits

- One model, three seeds.
- The weights of distillation (1) and EWC (100 and 10,000) were not tuned.
- EWC and prioritised replay were measured on the synthetic tasks only; EWC
  in the setting where it is known to be weakest (new classes, first task
  learned to zero loss).
- Switching compares stored weights on 32 instances.
- The embedding signal misses a change of inputs that leaves the mean
  embedding nearly where it was (Crop).
