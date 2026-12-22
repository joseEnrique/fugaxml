# Pipelines and incremental reading: correctness and cost

Date: 2026-12-22. Scope: `fugaxml.preprocessing` (transforms, `EntityFeatures`,
`Pipeline`), `CSVChunkStream`, `IterableStream`, and the options `on_window`
and `max_windows` of `prequential_evaluation`. Guide:
[examples/pipelines.md](../examples/pipelines.md).

Result: the transforms cost under a microsecond per event, a file of 2
million rows is read in 41 MB instead of 1,651 MB, and a pipeline is
evaluated by the Python loop, which is about 30 times slower than the
native loop of a tree alone.

## What was checked

All in `python/tests/test_preprocessing.py` and in the unit tests of
`crates/fugaxml/src/transform.rs`.

| Property | How it is checked |
|---|---|
| The transforms compute what they say | `Imputer`, `StandardScaler` and `OneHotEncoder` against NumPy on every prefix of 300 rows with missing values; `EntityFeatures` against a reference written in Python and against values computed by hand |
| State is per entity | The rows of two interleaved machines equal the rows of each machine run alone |
| The state is updated once per event | Under `DelayedLabels`, in a plain predict-then-train loop and with `train` alone, the representations equal those of a transform that saw each event once |
| Training uses the original representation | Labels delivered in reverse order: the learner is trained on the representations computed at prediction time |
| A prediction uses only what was available | Changing every label after instance 300 leaves the first 301 predictions identical |
| Blocks | A pipeline with `OnlineThresholds` in blocks of 1 and 7 gives the predictions and thresholds of a loop written by hand |
| A source read once | A generator is read exactly as far as the evaluation goes, and restarting it after reading raises |
| One class in a chunk | A CSV whose first three chunks hold one class gets the encoding of the schema in every chunk |
| Bounded memory | `max_entities` holds with 10 machines and a limit of 3; `max_windows` holds; no prediction is kept unless asked |
| Incremental metrics | `on_window` is called when 500, 1,000, 1,500, 2,000 and 2,350 instances of the source have been read, with the numbers of the native route |

## Cost

Machine: 16 virtual cores, 7 GB, no GPU. Python 3 from the project's
environment, FugaxML built with `maturin develop --release` at this commit.
Script: `docs/reports/pipelines/bench_pipelines.py`. Times are the best of
three runs; data from `numpy.random.default_rng(0)`.

Transforms, 200,000 rows of 10 columns (one nominal with 3 values), called
from Python one row at a time:

| Transform | Microseconds per `update` |
|---|---|
| `Imputer` | 0.43 |
| `StandardScaler` | 0.45 |
| `OneHotEncoder` | 0.43 |
| `EntityFeatures`: 1,000 machines, 7 value columns, lags 1 and 5, difference 1, window 10, one weighted mean, elapsed time | 0.81 |

Evaluation of 50,000 instances of the same data:

| | Seconds |
|---|---|
| `HoeffdingTree` alone, native loop | 0.014 |
| `HoeffdingTree` alone, Python loop | 0.255 |
| `Pipeline(Imputer, StandardScaler, OneHotEncoder, HoeffdingTree)` | 0.414 |

The three transforms add 0.16 s to the Python loop, 3.2 microseconds per
instance with the calls and the arrays between them. The distance to the
native loop is the Python loop itself.

Reading a CSV file of 2,000,000 rows and 10 numeric columns (174 MB), one
instance at a time, each in its own process:

| | Seconds | Peak resident memory |
|---|---|---|
| `CSVChunkStream`, chunks of 10,000 | 3.62 | 41 MB |
| `CSVStream` (the whole file) | 4.21 | 1,651 MB |

## Limits

- Not measured: transforms inside a native loop (there is none for
  pipelines), other chunk sizes, files with nominal columns.
- One machine, one run of each configuration beyond the best-of-three of
  the timings.
