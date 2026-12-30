# Datasets: synthetic and real

FugaxML makes synthetic streams itself and reads real data from files and
arrays. It does not download datasets: a download is a dependency on
somebody else's server, and the library promises the same result on every
run. This page lists the generators, shows how to put drift in them, and
says where the real datasets of the reports come from and how to read them.

## Synthetic streams

Fourteen generators live in `fugaxml.stream.generator`. They are endless,
and the same seed gives the same instances on every run. This prints what
each one produces with its default parameters:

```python
from fugaxml.stream import generator

names = ["SEA", "AgrawalGenerator", "RandomRBFGenerator", "RandomRBFGeneratorDrift", "RandomTreeGenerator",
         "HyperPlaneClassification", "HyperPlaneRegression", "LEDGenerator", "LEDGeneratorDrift",
         "WaveformGenerator", "WaveformGeneratorDrift", "STAGGERGenerator", "SineGenerator", "MixedGenerator"]
print(f"{'generator':26s} numeric nominal target")
for name in names:
    schema = getattr(generator, name)().get_schema()
    target = f"{schema.get_num_classes()} classes" if schema.is_classification() else "a number"
    print(f"{name:26s} {schema.get_num_numeric_attributes():7d} {schema.get_num_nominal_attributes():7d} {target}")
```

<!-- output -->
```text
generator                  numeric nominal target
SEA                              3       0 2 classes
AgrawalGenerator                 6       3 2 classes
RandomRBFGenerator              10       0 2 classes
RandomRBFGeneratorDrift         10       0 2 classes
RandomTreeGenerator              5       5 2 classes
HyperPlaneClassification        10       0 2 classes
HyperPlaneRegression            10       0 a number
LEDGenerator                     0      24 10 classes
LEDGeneratorDrift                0      24 10 classes
WaveformGenerator               21       0 3 classes
WaveformGeneratorDrift          21       0 3 classes
STAGGERGenerator                 0       3 2 classes
SineGenerator                    4       0 2 classes
MixedGenerator                   2       2 2 classes
```

What each one is for:

| Generator | The concept | Drift of its own |
|---|---|---|
| `SEA` | the sum of two of three numbers against a threshold; `function` 1 to 4 picks the threshold | no |
| `AgrawalGenerator` | loan applications; `classification_function` 1 to 10 | no |
| `RandomRBFGenerator` | Gaussian centroids, each with a class | no |
| `RandomRBFGeneratorDrift` | the same, and `number_of_drifting_centroids` move at `magnitude_of_change` | gradual, all the time |
| `RandomTreeGenerator` | a random decision tree labels random instances | no |
| `HyperPlaneClassification` | the side of a hyperplane | gradual, if `magnitude_of_change` is above 0 |
| `HyperPlaneRegression` | the distance to a hyperplane, a number | gradual, if `magnitude_of_change` is above 0 |
| `LEDGenerator` | the digit shown by a seven-segment display, with noise | no |
| `LEDGeneratorDrift` | the same, and `number_of_attributes_with_drift` segments swap places | when used inside a `DriftStream` |
| `WaveformGenerator` | three kinds of waves, combined in pairs | no |
| `WaveformGeneratorDrift` | the same, with attributes that swap places | when used inside a `DriftStream` |
| `STAGGERGenerator` | three nominal features; `classification_function` 1 to 3 | no |
| `SineGenerator` | a point above or below a sine curve; `classification_function` 1 to 4 | no |
| `MixedGenerator` | two Boolean and two numeric features; `function` 1 or 2 | no |

A generator is a stream like any other:

```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream.generator import RandomTreeGenerator

stream = RandomTreeGenerator(instance_random_seed=7)
results = prequential_evaluation(stream, HoeffdingTree(stream.get_schema()), max_instances=20_000)
print(f"{results.cumulative.accuracy():.2f} %")
```

<!-- output -->
```text
84.12 %
```

### Changes of concept where you want them

`DriftStream` joins concepts with drifts between them, at positions that
you choose, so that you know where the truth changes:

```python
from fugaxml.stream.drift import AbruptDrift, DriftStream, GradualDrift
from fugaxml.stream.generator import SEA

stream = DriftStream(stream=[
    SEA(function=1),
    AbruptDrift(position=10_000),
    SEA(function=3),
    GradualDrift(position=20_000, width=2_000),
    SEA(function=1),
])
results = prequential_evaluation(stream, HoeffdingTree(stream.get_schema()), max_instances=30_000, window_size=5_000)
print([round(a, 1) for a in results.windowed.accuracy()])
```

<!-- output -->
```text
[85.4, 87.3, 86.9, 87.4, 86.3, 87.1]
```

[The guide on concept drift](concept-drift.md) goes on from here, and
`RecurrentConceptDriftStream` repeats concepts in a cycle.

## Real datasets

A real dataset is a file or an array that you bring. `stream_from_file`
reads ARFF and CSV; `NumpyStream`, `PandasStream`, `PolarsStream`,
`ParquetStream` and `ArrowStream` read the rest
([Reading data](reading-data.md), [Data sources](data-sources.md)).

These are the real datasets that the reports of this repository use. None
of them is stored here; each report's script fetches its own.

| Dataset | Rows | Features | Target | Used in | Where the scripts take it from |
|---|---:|---|---|---|---|
| Electricity (Elec2) | 45,312 | 7 numeric, 1 nominal | 2 classes | benchmarks, tabular foundation models | the ARFF file of the MOA project, fetched by `benchmarks/compare.py` |
| Covertype | 581,012 | 10 numeric, 44 nominal | 7 classes | benchmarks, anomaly detection (classes 2 and 4) | the same for the benchmarks; `sklearn.datasets.fetch_covtype` for anomalies |
| Airlines | 539,383 | 3 numeric, 4 nominal | 2 classes | benchmarks | the ARFF file of the MOA project, fetched by `benchmarks/compare.py` |
| HTTP (KDD Cup 99) | 58,725 | 3 numeric | 3.8 % anomalies | anomaly detection and alerts | `sklearn.datasets.fetch_kddcup99(subset="http", percent10=True)` |
| Shuttle | 58,000 | 9 numeric | 7.2 % anomalies | anomaly detection and alerts | OpenML, dataset 40685 |
| UCR archive (five datasets) | see the report | one series each | classes | foundation models | timeseriesclassification.com, fetched by the report's script |

Reading one of them, once the file is on disk:

<!-- skip -->
```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import stream_from_file

stream = stream_from_file("benchmarks/data/real/electricity.arff")
results = prequential_evaluation(stream, HoeffdingTree(stream.get_schema()))
print(f"{results.cumulative.accuracy():.2f} %")
```

This block is not run when the page is checked, because the file is not
part of the repository. Run on 2026-12-30 with the three benchmark files, a
Hoeffding Tree with its defaults gave 81.95 % on Electricity, and over the
first 100,000 rows 85.24 % on Covertype and 66.78 % on Airlines.

A real dataset has an order, and the order is part of the data: read it as
it was recorded. Shuffling a stream removes its drift and makes every model
look better than it will be in use.
