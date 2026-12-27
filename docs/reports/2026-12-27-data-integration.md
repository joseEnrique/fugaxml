# Data sources, feature engineering and adapters

Date: 2026-12-27. Scope: the table and asynchronous streams, the new
transforms and `fugaxml.adapters`, all in 0.9.0.

Machine: 16 virtual cores (QEMU), 7.7 GiB, no GPU. Python 3.11.2, NumPy
2.4.6, pandas 2.3.3, pyarrow 27.0.0, Polars 2.2.0 (the build for
processors without AVX), scikit-learn 1.9.1, River 0.27.0, PySAD 0.10.1,
PyOD 3.6.10. One thread.

Script: `docs/reports/interop/bench.py`; every row it wrote is in
`docs/reports/interop/results.jsonl`. Accuracy experiments: seeds 0 to 4,
mean and deviation over the five. Times are of one run, except the
transforms (best of three).

## Summary

- **Sources.** The same 500,000 rows give the same instances through
  NumPy arrays, pandas, Polars, Arrow, Parquet and CSV in chunks (equal
  checksum). A frame costs 0.07 to 0.14 s to encode and then reads as fast
  as arrays (0.8 microseconds per instance); Arrow batches and Parquet
  cost 1.4 to 2.0, CSV in chunks 2.5.
- **Transforms.** The new per-column transforms cost 0.5 microseconds per
  instance of 22 columns, like `StandardScaler`. Those that keep a sorted
  window cost more as it grows: `RobustScaler` 2.3 with a window of 100
  and 5.7 with 1,000.
- **Feature selection.** With 5 informative columns among 50,
  `SelectKBest(5)` found the five in every seed and took a
  nearest-neighbour learner from 86.5 % to 93.8 %. It did not help naive
  Bayes (94.7 % to 94.8 %), which already weighs columns one by one.
- **A design changed by the measurement.** Unselected columns were first
  returned as 0, and naive Bayes fell to 49.9 %. They are now missing
  values.
- **Feature hashing costs accuracy** when the categories could have been
  listed: 600 categories hashed to 512 columns gave 73.5 %, against 87.4 %
  with one column per category. Negative result for hashing as a
  replacement of one-hot encoding; it is for categories that cannot be
  listed.
- **Adapters.** A model gives through its adapter the predictions of its
  own loop. The adapter adds little to scikit-learn and PySAD models
  (under 1 %) and 5.7 microseconds per instance to River's. FugaxML's own
  Hoeffding tree was 25 times faster than River's through the adapter at
  the same accuracy; its half-space trees 19 times faster than PySAD's.

## 1. Sources

500,000 rows: 10 numeric columns, two nominal (4 and 20 categories) and a
class. Parquet file 41.2 MB, CSV 97.9 MB. Each source is read in a
process of its own; the schema is given except where noted. "Load" is
the library reading the file into its own structure, "build" making the
stream, "read" iterating every instance. Peak memory is of the whole
process, imports included.

| Source | Load (s) | Build (s) | Read (s) | Microseconds per instance | Peak memory (MB) |
|---|---:|---:|---:|---:|---:|
| `NumpyStream` (arrays already encoded) | 0.00 | 0.04 | 0.45 | 0.90 | 231 |
| `PandasStream` | 0.07 | 0.14 | 0.41 | 0.83 | 325 |
| `PolarsStream` | 0.09 | 0.07 | 0.40 | 0.80 | 417 |
| `ArrowStream` (a table) | 0.04 | 0.00 | 0.68 | 1.36 | 299 |
| `ParquetStream`, batches of 10,000 | | 0.00 | 0.99 | 1.98 | 208 |
| `ParquetStream`, schema read from the file | | 0.07 | 0.71 | 1.41 | 237 |
| `CSVChunkStream`, chunks of 10,000 | | 0.00 | 1.26 | 2.52 | 125 |

- All seven read the same 500,000 instances: the sum of the first column
  is equal to the last digit printed.
- Reading the schema from the Parquet file took 0.07 s more, one pass over
  its columns. The two Parquet rows differ in reading time (0.99 and
  0.71 s) with the same work to do: that is the spread between runs.
- The Parquet stream does not load the file, and its peak is the lowest
  of the sources that use Arrow. How much of each peak is the imports was
  not separated; the CSV reader, which is in the Rust core and imports
  none of these libraries, peaks at 125 MB.
- The memory of `ParquetStream` on a file larger than memory was not
  measured: the test checks that one batch is held, not the peak.

## 2. Transforms

100,000 instances of 20 numeric and 2 nominal columns; microseconds per
`update`, the call from Python included.

| Transform | Microseconds |
|---|---:|
| `StandardScaler` (for reference) | 0.51 |
| `Imputer` | 0.51 |
| `OneHotEncoder` | 0.45 |
| `MinMaxScaler` | 0.46 |
| `MinMaxScaler(window_size=1000)` | 5.39 |
| `RobustScaler(window_size=100)` | 2.27 |
| `RobustScaler(window_size=1000)` | 5.65 |
| `RollingVariance`, 20 columns, window 100 | 1.05 |
| `RollingQuantiles`, 20 columns, window 100, 3 quantiles | 2.53 |
| `RollingQuantiles`, 20 columns, window 1,000, 3 quantiles | 5.95 |
| `FeatureHasher(64)` | 0.46 |
| `FeatureHasher(64).transform_record`, 22 entries | 3.46 |
| `VarianceThreshold` | 0.50 |
| `SelectKBest(5)`, `update` and `learn_target` | 1.69 |

The windowed transforms insert into and remove from a sorted array per
column, which is linear in the window; they were not optimised.

## 3. Feature selection

20,000 instances, 50 numeric columns, 2 classes; 5 columns chosen at
random carry the class (shifted by 0.5 to 1 deviation), 45 are noise.
Nearest neighbours: k = 5, window 1,000.

| Model | Accuracy (%) | Seconds |
|---|---:|---:|
| kNN | 86.7 ± 2.1 | 1.33 |
| `StandardScaler`, kNN | 86.5 ± 2.2 | 1.44 |
| `StandardScaler`, `SelectKBest(5)`, kNN | 93.8 ± 1.2 | 1.32 |
| `StandardScaler`, `SelectKBest(10)`, kNN | 89.0 ± 1.5 | 1.50 |
| `NaiveBayes` | 94.7 ± 1.1 | 0.02 |
| `SelectKBest(5)`, `NaiveBayes` | 94.8 ± 1.1 | 0.20 |

- The five informative columns were among the selected ones at the end of
  the stream in the five seeds, with k = 5 and with k = 10.
- Selection helps a learner that weighs every column equally (kNN, +7.3
  points) and not one that weighs each by what it has seen of it (naive
  Bayes, +0.1). With naive Bayes it only adds its cost.
- Selecting 10 lets five noise columns in and loses most of the gain.

With the first version, which returned unselected columns as 0, on seed
0: naive Bayes 49.9 % (96.4 % without selection), Hoeffding tree 92.6 %
(94.7 %), kNN 95.7 % (89.9 %). With missing values: 96.5 %, 95.6 % and
95.7 %. A column that held real values and then a run of zeros looks to
naive Bayes like a variable with almost no spread, and its densities
overwhelm the rest.

## 4. Feature hashing

20,000 instances, three nominal columns of 200 categories each; the class
depends on the category of the first two.

| Model | Columns | Accuracy (%) | Seconds |
|---|---:|---:|---:|
| `NaiveBayes` on the categories | 3 | 87.9 ± 0.3 | 0.10 |
| `OneHotEncoder`, `NaiveBayes` | 600 | 87.4 ± 0.2 | 0.34 |
| `FeatureHasher(512)`, `NaiveBayes` | 512 | 73.5 ± 0.9 | 0.29 |
| `FeatureHasher(128)`, `NaiveBayes` | 128 | 63.4 ± 0.5 | 0.18 |
| `FeatureHasher(32)`, `NaiveBayes` | 32 | 57.5 ± 1.3 | 0.15 |
| `HoeffdingTree` on the categories | 3 | 74.5 ± 1.3 | 0.10 |

Hashing 600 categories into 512 columns loses 14 points here, and into
32, 30. Only naive Bayes was tried behind the hasher; a linear model,
which is what the trick is usually paired with, was not. The hasher's
columns are those of scikit-learn's `FeatureHasher` (checked in the
tests on records with names never seen), so the loss is that of the
technique on this data, not of this implementation.

## 5. Adapters

Classification: 20,000 instances, 10 features. Microseconds per instance
of a prequential pass (predict, then learn).

| Model | Accuracy (%) | Microseconds |
|---|---:|---:|
| River `HoeffdingTreeClassifier`, River's own loop | 80.70 | 2.21 |
| the same through `RiverClassifier` | 80.70 | 7.90 |
| FugaxML `HoeffdingTree` | 80.96 | 0.31 |
| scikit-learn `SGDClassifier`, its own loop | 73.61 | 708.1 |
| the same through `SKLearnClassifier` | 73.61 | 710.6 |
| the same, `batch_size=32` | 73.39 | 143.8 |

Anomaly detection: 20,000 instances, 6 features, 1 % anomalies.

| Model | AUC | Microseconds |
|---|---:|---:|
| PySAD `HalfSpaceTrees`, its own loop | | 140.6 |
| the same through `PySADDetector` | 0.9861 | 139.2 |
| River `HalfSpaceTrees` through `RiverAnomalyDetector` | 0.9939 | 20.7 |
| PyOD `IForest`, `PyODDetector(1000, 250)` | 0.9930 | 5,550 |
| PyOD `IForest`, `PyODDetector(1000, 1000)` | 0.9884 | 5,070 |
| FugaxML `HalfSpaceTrees` | 0.9941 | 7.5 |
| FugaxML `OnlineIsolationForest` | 0.9963 | 11.5 |

- Through the adapter a model predicts what it predicts in its own loop:
  equal accuracy here, and equal predictions and scores one by one in the
  tests (River tree, scikit-learn coefficients, PySAD scores, PyOD scores
  after each refit).
- `RiverClassifier` costs 5.7 microseconds per instance over River's own
  loop: building the dict from the array, and the evaluation in Python.
  River's own loop here already includes building a dict per instance.
- A scikit-learn call per instance costs 0.7 ms, nearly all of it
  scikit-learn's overhead per call; `batch_size=32` divides it by 5.
- `PyODDetector` costs 5 ms per instance. Fitting four times less often
  changed it by 9 %, so the cost is not the refits: it is scoring one
  instance per call with a forest of 100 trees.
- FugaxML's Hoeffding tree: 7 times faster than River's in River's own
  loop and 25 times faster than River's through the adapter, with 0.26
  points more accuracy. FugaxML's half-space trees: 19 times faster than
  PySAD's and 2.8 times faster than River's, with an equal or higher AUC.
  One stream each, so the accuracy and AUC differences are not a ranking.

## Checks

- Every table source gives, bit for bit, the encoding written out by hand
  in the test; unknown categories are missing or an error in each of
  them, and an undeclared class always an error.
- `RobustScaler` equals scikit-learn's `RobustScaler` fitted on the same
  window (difference 0); `MinMaxScaler`, `RollingVariance` and
  `RollingQuantiles` equal NumPy on the window.
- `FeatureHasher` equals scikit-learn's `FeatureHasher` with and without
  alternating signs; MurmurHash3 gives its published test vectors.
- `SelectKBest` scores equal scikit-learn's `f_classif` and
  `r_regression` squared; in a `Pipeline` with labels 50 instances late
  they equal the scores computed directly.
- Tests: `test_tables.py` (6), `test_feature_engineering.py` (7),
  `test_adapters.py` (6), and four new ones in the Rust core.

## Limits

- Every accuracy experiment is synthetic, one scenario each.
- Times of one run on a virtual machine; the two Parquet rows show a
  spread of about 40 % between runs.
- No source was measured on a file larger than memory.
- `AsyncIterableStream` was tested, not measured.
- Adapters were measured with one model per library.
