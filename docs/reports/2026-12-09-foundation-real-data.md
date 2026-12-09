# Foundation learners on real time series

Date: 2026-12-09. Scope: the strategies of the two foundation reports, until
now measured only on four synthetic streams with one seed, on five real
datasets with three seeds.

Result: the picture of the synthetic streams does not carry over unchanged.
On stationary real streams, adapting the encoder online (LoRA with replay) is
the best strategy on two datasets by a wide margin and ties with the best on
the other three. Under an abrupt change of labels, an Adaptive Random Forest
(on the raw series or on the frozen embeddings) recovers faster than any
trained head, as it did on the synthetic streams.

## Setup

- Model `amazon/chronos-t5-tiny`, torch backend, fugaxml 0.2.0 from PyPI,
  torch 2.11.0+cu128, on an RTX 4060 and an RTX 2070 (the machine of the
  [GPU report](2026-12-09-foundation-gpu.md)).
- Datasets from the UCR archive (timeseriesclassification.com), training and
  test parts together. They are downloaded by the script, not stored here.
- Each stream: the dataset shuffled with the seed, first 5,000 series, each
  series one instance. Seeds 1, 2, 3. Test-then-train.
- Two scenarios. Stationary: the shuffled stream. Label swap: from instance
  2,500 on, class k is labelled k + 1 (the inputs do not change, the concept
  does).
- Settings are those of the synthetic reports and were not tuned on these
  data: LoRA rank 8, alpha 16, learning rate 1e-3, head learning rate 0.2,
  microbatch 32, reservoir replay of 1,024, ADWIN as the detector; Adaptive
  Random Forest (ARF) with 10 trees.

| Dataset | Series | Length | Classes | What it is |
|---|---|---|---|---|
| ECG5000 | 5,000 | 140 | 5 | heartbeats |
| ElectricDevices | 16,637 | 96 | 7 | household electricity use |
| FordA | 4,921 | 500 | 2 | engine noise |
| Wafer | 7,164 | 152 | 2 | semiconductor process sensor |
| Crop | 24,000 | 46 | 24 | satellite image time series |

Reproduce with `python docs/reports/foundation/bench_real.py [device]`; raw
output in `foundation/results_real.json`.

## Stationary streams

Prequential accuracy in percent, mean ± standard deviation over the three
seeds. The first row is the share of the most frequent class, for reference.

| Strategy | ECG5000 | ElectricDevices | FordA | Wafer | Crop |
|---|---|---|---|---|---|
| Majority class share | 57.7 | 26.2 | 51.9 | 89.8 | 4.9 |
| Raw series + ARF | 92.6 ± 0.3 | 57.3 ± 1.0 | 62.5 ± 0.4 | 98.6 ± 0.1 | 53.9 ± 0.6 |
| Frozen encoder + Naive Bayes | 81.9 ± 0.6 | 60.0 ± 1.0 | 73.8 ± 0.2 | 97.4 ± 0.2 | 54.0 ± 0.3 |
| Frozen encoder + ARF | 91.2 ± 0.3 | 67.5 ± 0.6 | 81.0 ± 0.3 | 97.8 ± 0.4 | 50.9 ± 0.5 |
| Linear head | 91.9 ± 0.1 | 70.6 ± 0.6 | 76.9 ± 1.3 | 97.5 ± 0.2 | 50.8 ± 0.4 |
| LoRA | 92.6 ± 0.1 | 72.5 ± 1.0 | 82.4 ± 1.2 | 98.1 ± 0.2 | 52.2 ± 0.4 |
| LoRA + replay | 92.6 ± 0.2 | 74.6 ± 0.6 | 83.9 ± 1.0 | 98.2 ± 0.2 | 54.6 ± 0.8 |
| Drift-aware LoRA, continuous | 92.6 ± 0.2 | 74.6 ± 0.6 | 83.9 ± 1.0 | 98.2 ± 0.2 | 54.6 ± 0.8 |

The drift-aware learner made no detection on any stationary stream, so it is
identical to LoRA + replay here.

- ElectricDevices and FordA: LoRA + replay beats the raw series with ARF by
  17 and 21 points, and the frozen encoder with ARF by 7 and 3.
- ECG5000, Wafer and Crop: every strategy is within about 3 points of the
  raw series with ARF, except Naive Bayes on embeddings on ECG5000 (11
  below). The pretrained model adds nothing there.
- Replay helps on stationary data (it is a second pass over old instances):
  LoRA + replay is never below LoRA alone.

## Label swap at instance 2,500

Accuracy over the whole stream:

| Strategy | ECG5000 | ElectricDevices | FordA | Wafer | Crop |
|---|---|---|---|---|---|
| Majority class share | 57.7 | 26.2 | 51.9 | 89.8 | 4.9 |
| Raw series + ARF | 90.6 ± 0.2 | 53.0 ± 0.7 | 57.3 ± 0.3 | 97.1 ± 0.2 | 52.4 ± 0.4 |
| Frozen encoder + Naive Bayes | 55.0 ± 0.4 | 37.0 ± 1.3 | 50.7 ± 0.7 | 62.7 ± 0.5 | 33.4 ± 0.3 |
| Frozen encoder + ARF | 89.2 ± 0.3 | 62.1 ± 0.4 | 78.3 ± 0.3 | 96.3 ± 0.2 | 49.6 ± 0.5 |
| Linear head | 86.4 ± 0.1 | 61.8 ± 0.4 | 64.4 ± 0.8 | 92.4 ± 0.3 | 41.2 ± 0.3 |
| LoRA | 87.1 ± 0.2 | 62.1 ± 1.0 | 71.0 ± 1.6 | 92.0 ± 0.7 | 41.8 ± 0.2 |
| LoRA + replay | 80.9 ± 1.1 | 57.6 ± 1.2 | 67.2 ± 0.3 | 84.3 ± 0.8 | 39.9 ± 0.5 |
| Drift-aware LoRA, continuous | 89.6 ± 0.1 | 66.5 ± 1.3 | 76.3 ± 0.5 | 94.6 ± 0.6 | 46.7 ± 0.3 |

Accuracy over the 500 instances after the swap:

| Strategy | ECG5000 | ElectricDevices | FordA | Wafer | Crop |
|---|---|---|---|---|---|
| Raw series + ARF | 81.5 | 41.9 | 39.0 | 88.4 | 40.5 |
| Frozen encoder + Naive Bayes | 6.9 | 6.8 | 25.3 | 11.8 | 4.7 |
| Frozen encoder + ARF | 81.0 | 46.8 | 67.0 | 87.7 | 39.8 |
| Linear head | 50.8 | 26.7 | 26.3 | 74.9 | 6.5 |
| LoRA | 42.6 | 23.5 | 20.2 | 55.1 | 6.3 |
| LoRA + replay | 37.4 | 17.3 | 17.9 | 34.0 | 4.5 |
| Drift-aware LoRA, continuous | 67.0 | 37.9 | 46.6 | 71.3 | 18.8 |

| | ECG5000 | ElectricDevices | FordA | Wafer | Crop |
|---|---|---|---|---|---|
| Detections per seed, label swap | 2, 2, 2 | 2, 2, 3 | 2, 3, 1 | 2, 3, 3 | 2, 3, 2 |

- An ARF recovers fastest on every dataset, on the raw series or on the
  embeddings: it replaces trees when its own detectors fire. With frozen
  embeddings as input it is the best strategy on FordA.
- Among the trained heads, the drift-aware learner has the best accuracy
  over the whole stream on all five datasets, and it is the best strategy
  overall on ElectricDevices. It detected the
  swap in every run (the extra detections are the recovery itself).
- Replay without drift handling is the worst trained strategy after a swap:
  the buffer keeps replaying the old labels. Naive Bayes on embeddings never
  recovers because it cannot forget.

## Limits

- One model (Chronos-T5 tiny) and the first 5,000 series of each dataset.
- The streams are shuffled: there is no natural drift in them. The label swap
  is injected, and it is the hardest kind for a classifier with memory.
- UCR series are z-normalised and of fixed length; streams of raw sensor
  windows may behave differently.
- Hyperparameters were not tuned per dataset, for any strategy.
- No baseline from another library (River, Deep-River) was run.
