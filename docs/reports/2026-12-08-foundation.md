# Foundation models: online transfer learning with a frozen Chronos encoder

2026-12-08. Code: `crates/fugaxml-foundation`, `python/fugaxml/foundation`.
Scripts and raw results: `docs/reports/foundation/`. Guide: `docs/foundation.md`.

## Summary

- `amazon/chronos-t5-tiny` runs in Rust on Candle and matches the official
  PyTorch implementation: same tokens, scale, embeddings (within 1e-4) and
  decoder logits (within 2e-3).
- On four synthetic drifting streams of time-series windows, an Adaptive
  Random Forest on the frozen encoder's embeddings reaches 96.6 to 99.0 %
  prequential accuracy. The same forest on the raw windows reaches 42.7 to
  46.7 %.
- The encoder does not handle drift. On the embeddings, Naive Bayes and a
  Hoeffding Tree (which never forget) score 0 % in the 300 instances after an
  abrupt change of labels, and a head that stops learning stays at 0 %. The
  recovery comes from the online learner on top.
- The Rust encoder is slower than PyTorch on this machine: about 2 times
  slower with 1 and with 4 threads. It is the dominant cost: 14 to 38 ms per
  window against 0.1 ms for the forest. For that reason `fugaxml.foundation`
  also has a PyTorch backend, which is the default when PyTorch is installed.

## What was compared

Of the six strategies in the project brief, three exist and were measured;
the other three need training the encoder, which is not implemented.

| Strategy | Measured |
|---|---|
| 1. Classical online estimator on the raw windows | yes |
| 2. Frozen encoder, static head (Naive Bayes trained on the first 500 instances) | yes |
| 3. Frozen encoder, online head | yes |
| 4. Online LoRA | not implemented |
| 5. Online LoRA with replay | not implemented |
| 6. Drift-aware adaptation of the encoder | not implemented |

## Streams

3,000 windows of 64 values. The class is the waveform (sine, sawtooth or
square); level, amplitude, period and phase are random, plus 2 % noise. The
concept changes by renaming the classes:

- abrupt: at instance 1500;
- gradual: the new concept is drawn with a probability that rises from 0 to 1
  between 1350 and 1650;
- recurring: new concept from 1000 to 2000, then the first one again;
- incremental: between 1000 and 2000 each class's waveform turns into the
  next class's.

These streams were built so that the class depends on the shape of the
window and not on its values at fixed positions (the phase is random). That
is the case a time-series encoder is made for and the worst case for a model
that reads raw positions, so the gap below is not a general result. One seed,
one run.

Every model is evaluated test-then-train. The encoder embeds each window on
its own and never learns, so no label and no later window can reach a
prediction. "ms per instance" includes the embedding (single run, all 16
virtual cores).

## Accuracy (%)

### Abrupt drift (concept changes at 1500)

| Strategy | Accuracy | 300 after each change | Last 500 | ms per instance |
|---|---|---|---|---|
| raw windows + online NaiveBayes | 34.5 | 31.7 | 34.0 | 0.002 |
| raw windows + online HoeffdingTree | 34.5 | 31.7 | 34.0 | 0.002 |
| raw windows + online AdaptiveRandomForest | 44.6 | 34.0 | 52.0 | 0.064 |
| frozen encoder + static NaiveBayes | 49.7 | 0.0 | 0.0 | 19.256 |
| frozen encoder + online NaiveBayes | 58.4 | 0.0 | 39.8 | 19.255 |
| frozen encoder + online HoeffdingTree | 58.4 | 0.0 | 39.8 | 19.257 |
| frozen encoder + online AdaptiveRandomForest | 98.2 | 87.3 | 99.8 | 19.399 |

### Gradual drift (concept changes at 1650)

| Strategy | Accuracy | 300 after each change | Last 500 | ms per instance |
|---|---|---|---|---|
| raw windows + online NaiveBayes | 35.7 | 34.0 | 37.4 | 0.001 |
| raw windows + online HoeffdingTree | 35.4 | 34.0 | 37.4 | 0.002 |
| raw windows + online AdaptiveRandomForest | 46.7 | 38.3 | 56.8 | 0.065 |
| frozen encoder + static NaiveBayes | 49.8 | 0.0 | 0.0 | 20.160 |
| frozen encoder + online NaiveBayes | 58.0 | 0.3 | 34.8 | 20.160 |
| frozen encoder + online HoeffdingTree | 58.0 | 0.3 | 34.8 | 20.161 |
| frozen encoder + online AdaptiveRandomForest | 96.6 | 99.3 | 99.8 | 20.314 |

### Recurring drift (concept changes at 1000, 2000)

| Strategy | Accuracy | 300 after each change | Last 500 | ms per instance |
|---|---|---|---|---|
| raw windows + online NaiveBayes | 35.0 | 34.5 | 30.8 | 0.001 |
| raw windows + online HoeffdingTree | 35.0 | 34.5 | 30.8 | 0.002 |
| raw windows + online AdaptiveRandomForest | 42.7 | 29.5 | 49.6 | 0.069 |
| frozen encoder + static NaiveBayes | 66.4 | 50.0 | 100.0 | 20.160 |
| frozen encoder + online NaiveBayes | 62.0 | 31.3 | 75.4 | 20.160 |
| frozen encoder + online HoeffdingTree | 62.0 | 31.3 | 75.4 | 20.161 |
| frozen encoder + online AdaptiveRandomForest | 96.7 | 86.5 | 100.0 | 20.404 |

### Incremental drift (concept changes at 2000)

| Strategy | Accuracy | 300 after each change | Last 500 | ms per instance |
|---|---|---|---|---|
| raw windows + online NaiveBayes | 36.0 | 35.7 | 31.4 | 0.001 |
| raw windows + online HoeffdingTree | 36.0 | 35.7 | 31.4 | 0.002 |
| raw windows + online AdaptiveRandomForest | 46.5 | 39.3 | 54.4 | 0.063 |
| frozen encoder + static NaiveBayes | 50.4 | 0.0 | 0.2 | 20.125 |
| frozen encoder + online NaiveBayes | 58.9 | 7.0 | 34.0 | 20.124 |
| frozen encoder + online HoeffdingTree | 90.7 | 100.0 | 98.4 | 20.125 |
| frozen encoder + online AdaptiveRandomForest | 99.0 | 99.7 | 99.6 | 20.297 |

Columns: prequential accuracy over the whole stream; mean accuracy over the
300 instances after each concept change; accuracy over the last 500.

Naive Bayes and Hoeffding Tree give the same figures on three streams because
the tree does not split there and its leaves predict with Naive Bayes. On the
recurring stream the static head ends at 100 % only because the stream
returns to the concept it was trained on.

## Embedding latency against PyTorch

Same model, same 300 windows of 64 values, one window per call, float32, CPU.
PyTorch 2.15.0 with `chronos-forecasting` 3.0.0 (`ChronosPipeline.embed`);
Candle 0.11.1. Median and 95th percentile in milliseconds, one run each.

| Threads | Candle (FugaxML) median | p95 | PyTorch median | p95 |
|---|---|---|---|---|
| 1 | 37.9 | 64.3 | 17.6 | 37.3 |
| 4 | 13.7 | 18.9 | 6.4 | 7.2 |
| 16 (default) | 17.8 | 23.4 | 22.4 | 38.5 |

Both get worse with 16 threads than with 4; with every core Candle is ahead,
but the best configuration of each (4 threads) has PyTorch 2.1 times faster.

The PyTorch backend of `fugaxml.foundation` wraps the same pipeline. Through
it, with 4 threads: 8.0 ms per window one by one and 4.2 ms per window when a
2-D array is embedded in batches of 64 (1 thread: 18.6 and 14.7 ms). The
accuracy tables above were produced with the Candle backend; the embeddings
of the two backends agree within 1e-4.

Other costs, measured once:

| | FugaxML | PyTorch + chronos-forecasting |
|---|---|---|
| Import | 0.15 s | 3.6 s |
| Model load, files cached | 0.12 s | 0.10 to 0.14 s |
| Installed size | 5.3 MB native module | 778 MB (`torch` alone) |
| Peak memory of the whole benchmark process | 103 MB | not measured |

Machine: QEMU virtual CPU, 16 cores, SSE4.2 without AVX, 7 GB RAM. Without
AVX both libraries run their slowest kernels, so the ratio may differ on
other hardware.

## Not measured

Throughput under concurrent load, GPU, batched inference, forgetting and
forward/backward transfer (there is no encoder training to forget), River and
Deep-River baselines, real datasets.

## Reproduce

```
python docs/reports/foundation/bench.py              # accuracy -> results.json
RAYON_NUM_THREADS=4 python docs/reports/foundation/bench.py --latency
python docs/reports/foundation/bench_torch.py 4      # needs chronos-forecasting
```
