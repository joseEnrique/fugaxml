# Online deep learning: partial labels, learned thresholds, blocks, GPU, targets and forgetting

Date: 2026-12-27. Scope: what 0.9.0 adds to `fugaxml.deep` and to the
evaluators around it.

Machines:

- "kafka" (accuracy experiments): 16 virtual cores (QEMU), 7.7 GiB, no
  GPU. Python 3.11.2, PyTorch 2.15.0 (CPU), NumPy 2.4.6. One PyTorch
  thread per run.
- "megatron" (cost by device, GPU checks): Intel Core i7-6700K, 22 GB,
  Ubuntu 24.10; NVIDIA GeForce RTX 4060 (`cuda`) and RTX 2070 (`cuda:1`),
  8 GB each. Python 3.12.13, PyTorch 2.11.0 with CUDA 12.8, NumPy 2.5.5.
  There the Rust core is that of FugaxML 0.8.0 from PyPI and the Python
  files of `fugaxml.deep` and `fugaxml.evaluation` are those of this
  change (it adds nothing to the core).

Script: `docs/reports/deep/bench_090.py`; every row it wrote is in
`docs/reports/deep/results_090.jsonl`. Seeds 0 to 4 in every accuracy
experiment; values are the mean and the deviation over the five.

## Summary

- **Partial labels.** With half of the labels hidden, the masked loss
  keeps a macro-F1 of 60.9 (66.3 with every label); treating the hidden
  labels as negatives gives 30.3.
- **Adaptive focal loss with learned thresholds.** `OnlineThresholds`
  corrects what the adaptive loss does wrong at 0.5: macro-F1 goes from
  56.7 to 62.6, in the five seeds. The combination does not beat the plain
  focal loss at 0.5 (66.3), and learned thresholds lower the F1 of the
  other two losses. Negative result for the combination as the best
  choice on this stream.
- **Blocks.** `predict_batch` gives the predictions of `predict`, 2.6 to
  84 times cheaper per row on a CPU and 52 to 600 on a GPU, depending on
  the module.
- **GPU.** Small modules (the ones of the guide) train as fast on one CPU
  thread as on a GPU; from a few million weights, or a long recurrent
  window, a GPU trains 13 to 137 times faster. Predicting one instance at
  a time is slower on a GPU for small modules.
- **Mixed precision.** Slower for every module but the largest: it helps
  only the 2x256 LSTM over 64 steps (training in batches of 256: 1.3 times
  faster on the RTX 4060, 1.9 on the RTX 2070; prediction in blocks: 1.7
  and 2.8) and block prediction with the 5-million-weight network (1.5 and
  2.0). Probabilities move by less than 0.0001. On a CPU the option does
  nothing: PyTorch failed to run an LSTM in half precision there.
- **Target normalisation.** With targets around 5,000 (deviation 470), the
  mean absolute error of the second half of the stream is 44 with
  `normalize_targets` and 985 without. With targets already near 0 it
  changes little (0.1 and 0.2).
- **Forgetting.** On five tasks in sequence a network without replay ends
  with an average accuracy of 0.58 and a forgetting of 0.53; with a
  reservoir of 1,000 instances, 0.98 and 0.02. Its learning accuracy
  (plasticity) is 1.00 in both.

## 1. Partial labels

Stream: the per-machine LSTM of `python/examples/lstm_per_machine.py`
(40,000 synthetic readings, 4 machines, 3 failure modes positive in
10.8 %, 4.5 % and 2.5 % of the readings; the first 4,000 are not
scored), focal loss. Before training, each label of each reading is
hidden with probability 0.5. Metrics are against every true label, at a
threshold of 0.5.

| Training targets | Macro-F1 | Macro PR-AUC | Predicted positive per label (%) |
|---|---:|---:|---|
| every label | 66.3 ± 0.8 | 0.736 | 9.6, 3.1, 1.2 |
| half hidden, as -1 (masked loss) | 60.9 ± 1.1 | 0.692 | 9.4, 2.4, 1.1 |
| half hidden, written as 0 | 30.3 ± 3.4 | 0.670 | 3.5, 0.7, 0.4 |

Written as 0, a hidden positive teaches the network that the label is
absent, and it predicts a third of the positives it should. Masked, the
cost of losing half of the labels is 5.4 points.

## 2. Losses and thresholds

Same stream, every label known. Each learner is inside `OnlineThresholds`
(defaults), so one run gives the decisions at 0.5 and those with the
thresholds learned on the stream; the thresholds do not change training.

| Loss | Macro-F1 at 0.5 | Macro-F1, learned thresholds | Hamming loss at 0.5 | learned | Macro PR-AUC | Macro ECE |
|---|---:|---:|---:|---:|---:|---:|
| binary cross-entropy | 53.6 ± 1.9 | 49.6 ± 0.8 | 3.3 | 7.4 | 0.652 | 0.014 |
| `FocalLoss` | 66.3 ± 0.8 | 59.3 ± 1.5 | 2.8 | 4.7 | 0.736 | 0.123 |
| `AdaptiveFocalLoss` | 56.7 ± 0.8 | 62.6 ± 2.5 | 6.4 | 4.3 | 0.725 | 0.250 |

F1 per label (overheating, bearing, leak):

| Loss | at 0.5 | learned thresholds | mean thresholds learned |
|---|---|---|---|
| binary cross-entropy | 79.3, 41.0, 40.5 | 79.2, 39.1, 30.4 | 0.50, 0.28, 0.38 |
| `FocalLoss` | 82.2, 59.5, 57.3 | 82.0, 54.3, 41.7 | 0.50, 0.45, 0.48 |
| `AdaptiveFocalLoss` | 71.2, 57.8, 41.3 | 82.3, 57.4, 48.1 | 0.65, 0.61, 0.64 |

- The adaptive loss predicts 17.0 %, 9.6 % and 6.1 % of positives at 0.5
  (true: 10.8, 4.5, 2.5). The learned thresholds (about 0.63) bring that
  to 10.7, 8.9 and 4.0, and the macro-F1 up by 5.9 points, in 5 of 5
  seeds.
- For the other two losses the learned thresholds are worse in 9 of 10
  runs: they lower the thresholds of the rare labels and the predicted
  positives of the rarest go from about 1 % to 4.5 and 6.6 %. Why was not
  investigated; the rare labels come in episodes, and thresholds chosen
  on the counts of the whole past may be too low between episodes.
- The ranking is close (PR-AUC 0.736 and 0.725 for the two focal losses);
  the adaptive loss is the least calibrated (ECE 0.25), which is what its
  weights do by design.
- Best on this stream: the plain focal loss at 0.5. The adaptive loss is
  usable only with learned thresholds, and then it is 3.7 points behind.

One synthetic scenario and five seeds; `OnlineThresholds` was not tuned
(`decay`, `min_positives` at their defaults).

## 3. Blocks, devices and mixed precision

Four modules with 4 classes, on megatron. Training cost is per instance,
`train` included, over 4,096 instances after 512 of warm-up; "one" is
`predict` on one instance; "block" is `predict_batch` over 8,192 rows in
blocks of 1,024. CPU: one thread. Microseconds.

Training, micro-batches of 16:

| Module (weights) | CPU | RTX 4060 | 4060 mixed | RTX 2070 | 2070 mixed |
|---|---:|---:|---:|---:|---:|
| LSTM 16, window 12x3 (1,412) | 67.7 | 93.0 | 132.8 | 90.6 | 130.3 |
| MLP 2x256, 64 inputs (83,460) | 60.4 | 72.4 | 98.6 | 70.2 | 97.1 |
| MLP 2x2048, 512 inputs (5,255,172) | 2,836.3 | 150.9 | 181.0 | 142.0 | 180.3 |
| LSTM 2x256, window 64x16 (807,940) | 3,985.0 | 250.8 | 315.5 | 299.4 | 327.8 |

Training, micro-batches of 256:

| Module | CPU | RTX 4060 | 4060 mixed | RTX 2070 | 2070 mixed |
|---|---:|---:|---:|---:|---:|
| LSTM 16 | 10.8 | 7.8 | 10.3 | 7.6 | 10.1 |
| MLP 2x256 | 9.9 | 6.4 | 8.1 | 6.3 | 9.2 |
| MLP 2x2048 | 420.6 | 14.2 | 15.6 | 13.5 | 15.2 |
| LSTM 2x256 | 4,526.1 | 42.5 | 33.1 | 76.6 | 39.5 |

Prediction, one instance per call:

| Module | CPU | RTX 4060 | 4060 mixed | RTX 2070 | 2070 mixed |
|---|---:|---:|---:|---:|---:|
| LSTM 16 | 204.1 | 283.9 | 577.3 | 279.9 | 575.3 |
| MLP 2x256 | 90.4 | 218.8 | 302.2 | 211.6 | 320.9 |
| MLP 2x2048 | 1,085.9 | 215.9 | 307.8 | 211.0 | 311.4 |
| LSTM 2x256 | 3,532.2 | 1,196.4 | 1,678.2 | 1,166.3 | 1,652.6 |

Prediction in blocks, per row:

| Module | CPU | RTX 4060 | 4060 mixed | RTX 2070 | 2070 mixed |
|---|---:|---:|---:|---:|---:|
| LSTM 16 | 2.43 | 0.80 | 0.75 | 0.77 | 0.71 |
| MLP 2x256 | 1.84 | 0.36 | 0.47 | 0.31 | 0.42 |
| MLP 2x2048 | 98.35 | 2.04 | 1.39 | 2.09 | 1.04 |
| LSTM 2x256 | 1,341.14 | 13.36 | 7.88 | 22.47 | 7.92 |

- A block is cheaper than calls one by one on every device. On the CPU:
  84 times for the small LSTM, 49 for the small MLP, 11 for the large MLP
  and 2.6 for the large LSTM (the pass itself dominates there). On a GPU:
  52 to 608 times.
- Larger micro-batches are what makes a GPU pay: at 16 the small modules
  are slower on the GPU than on one CPU thread; at 256 they are 1.4 to 1.6
  times faster. The two large modules are 13 to 20 times faster at 16 and
  30 to 137 times at 256.
- With the same weights, the probabilities in mixed precision differ from
  those in float32 by at most 0.00006.

## 4. Regression targets

20,000 instances, 8 features, target `offset + spread * (sin(x0) + x1^2
+ noise)`; a 8-32-1 network, Adam with a learning rate of 0.01.

| Target | `normalize_targets` | MAE, first 2,000 | MAE, last 10,000 |
|---|---|---:|---:|
| offset 0, spread 1 (deviation 1.6) | no | 0.7 | 0.2 |
| | yes | 0.7 | 0.1 |
| offset 5,000, spread 300 (deviation 470) | no | 5,265.6 ± 6.2 | 985.2 ± 9.7 |
| | yes | 210.4 ± 12.9 | 44.3 ± 1.5 |

Without it, after 20,000 instances the network is still climbing towards
the level of the target.

## 5. Forgetting and plasticity

Five tasks, 3,000 instances each, one after another: the same four
classes (Gaussian blobs in 20 features) with the features in another
order in every task; a 20-64-4 network. After each task the learner is
scored on 1,000 held-out instances of every task (`predict_batch`), and
`continual_metrics` reads the matrix.

| | No replay | `ReservoirReplay(1000)` |
|---|---:|---:|
| Average accuracy | 0.576 ± 0.038 | 0.981 ± 0.012 |
| Backward transfer | -0.529 ± 0.046 | -0.020 ± 0.011 |
| Forgetting | 0.529 ± 0.046 | 0.020 ± 0.011 |
| Learning accuracy | 0.999 ± 0.001 | 0.997 ± 0.003 |
| Forward transfer | 0.098 ± 0.144 | 0.083 ± 0.129 |

Accuracy on the first task after each of the five, seed 0: 1.00, 0.39,
0.53, 0.41, 0.16 without replay; 1.00, 0.99, 0.99, 0.99, 0.97 with it.
Forward transfer is noise here (its deviation is larger than its value):
the tasks share nothing a network could carry forward.

The definitions were taken from the papers and checked on a matrix
worked by hand (in the tests): average accuracy, backward and forward
transfer from Lopez-Paz and Ranzato (2017); forgetting and intransigence
from Chaudhry et al. (2018); learning accuracy from Riemer et al. (2019),
who describe it in words. None of them calls one formula "plasticity":
`learning_accuracy` and `intransigence` are the two measures of it here.
Intransigence needs a model trained on all the tasks together and was
not measured.

## Checks

- A step with unknown labels equals, to 1e-6, the step computed by hand
  on the known labels alone, with the default loss and with a PyTorch
  loss that knows nothing of -1; unknown labels give a gradient of
  exactly 0 with every loss of the module.
- `predict_batch` and `predict_proba_batch` equal `predict` and
  `predict_proba` for the three kinds of schema.
- On each GPU: a learner with mixed precision, partial labels, the
  adaptive loss and gradient clipping, stopped at instance 603 and
  resumed from its checkpoint, gives bit for bit the probabilities of the
  run that was not stopped.
- A checkpoint written by FugaxML 0.8.0 (format 1) loads and, after 60
  more instances, gives the probabilities that version gave, to 1e-6.
- The macro metrics of `MultiLabelProbabilisticEvaluator` equal the mean
  of one `ProbabilisticEvaluator` per label.
- Tests: `python/tests/test_deep.py`; the GPU test passed on each card
  and is skipped on a machine without one.

## Limits

- Every accuracy experiment is synthetic, one scenario each.
- Mixed precision was measured for speed and for the distance between
  probabilities, not for its effect on accuracy over a long stream.
- GPU memory was not measured.
- Only `float16` autocast on CUDA; other accelerators were not tried.
- Target normalisation was measured on a stationary target.
