"""Measurements of the 0.9.0 data sources, transforms and adapters; rows are appended to results.jsonl.

    python bench.py sources     # time and peak memory to read 500,000 rows from each source
    python bench.py transforms  # cost of an update of each transform
    python bench.py selection   # accuracy with SelectKBest and with FeatureHasher, 5 seeds
    python bench.py adapters    # a model through its adapter, in its own loop, and FugaxML's own counterpart

Each source is read in a process of its own, so its peak memory is its own. One thread.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROWS, SEEDS = 500_000, 5


def write(row):
    with open(os.path.join(HERE, "results.jsonl"), "a") as out:
        out.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


# -- sources -----------------------------------------------------------------------------------------------------
def peak_kb() -> int:
    """The high-water mark of this process's memory (VmHWM; `ru_maxrss` would carry over the parent's)."""
    return next(int(line.split()[1]) for line in open("/proc/self/status") if line.startswith("VmHWM"))


def table(rows=ROWS):
    import pandas as pd

    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"v{i}": rng.normal(size=rows) for i in range(10)})
    df["kind"] = rng.choice(["a", "b", "c", "d"], rows)
    df["site"] = rng.choice([f"s{i}" for i in range(20)], rows)
    df["y"] = np.where(df.v0 + (df.kind == "a") > 0, "yes", "no")
    return df


def read_one(source, folder):
    """Run in a child process: builds the stream, reads every instance, reports times and peak memory."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fugaxml.stream import ArrowStream, CSVChunkStream, NumpyStream, PandasStream, ParquetStream, PolarsStream, Schema

    names = [f"v{i}" for i in range(10)] + ["kind", "site"]
    schema = Schema(names, ["no", "yes"], {"kind": ["a", "b", "c", "d"], "site": sorted(f"s{i}" for i in range(20))}, "y")
    parquet, csv = os.path.join(folder, "data.parquet"), os.path.join(folder, "data.csv")
    start = time.perf_counter()
    if source == "numpy":  # the arrays already encoded: the floor
        data = np.load(os.path.join(folder, "data.npz"))
        loaded = time.perf_counter()
        stream = NumpyStream(data["X"], data["y"])
    elif source == "pandas":
        frame = pd.read_parquet(parquet)
        loaded = time.perf_counter()
        stream = PandasStream(frame, schema=schema)
    elif source == "polars":
        import polars as pl
        frame = pl.read_parquet(parquet)
        loaded = time.perf_counter()
        stream = PolarsStream(frame, schema=schema)
    elif source == "arrow":
        frame = pq.read_table(parquet)
        loaded = time.perf_counter()
        stream = ArrowStream(frame, schema=schema)
    elif source == "parquet":
        loaded = time.perf_counter()
        stream = ParquetStream(parquet, schema=schema, batch_size=10_000)
    elif source == "parquet, schema read from the file":
        loaded = time.perf_counter()
        stream = ParquetStream(parquet, target="y", batch_size=10_000)
    elif source == "csv in chunks":
        loaded = time.perf_counter()
        stream = CSVChunkStream(csv, schema, chunk_size=10_000)
    built = time.perf_counter()
    count, total = 0, 0.0
    for instance in stream:
        count += 1
        total += instance.x[0]
    end = time.perf_counter()
    print(json.dumps({"part": "sources", "source": source, "rows": count, "load_seconds": round(loaded - start, 3),
                      "build_seconds": round(built - loaded, 3), "iterate_seconds": round(end - built, 3),
                      "microseconds_per_instance": round(1e6 * (end - built) / count, 3),
                      "peak_rss_mb": round(peak_kb() / 1024, 1), "checksum": round(total, 6)}))


def sources():
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fugaxml.stream import PandasStream

    with tempfile.TemporaryDirectory() as folder:
        df = table()
        pq.write_table(pa.Table.from_pandas(df), os.path.join(folder, "data.parquet"))
        df.to_csv(os.path.join(folder, "data.csv"), index=False)
        stream = PandasStream(df, target="y")
        np.savez(os.path.join(folder, "data.npz"), X=stream._X, y=stream._y)
        sizes = {name: round(os.path.getsize(os.path.join(folder, f"data.{name}")) / 2**20, 1) for name in ("parquet", "csv", "npz")}
        del df, stream
        for source in ("numpy", "pandas", "polars", "arrow", "parquet", "parquet, schema read from the file", "csv in chunks"):
            out = subprocess.run([sys.executable, __file__, "read_one", source, folder], capture_output=True, text=True, check=True)
            write({**json.loads(out.stdout.strip().split("\n")[-1]), "file_mb": sizes})


# -- transforms --------------------------------------------------------------------------------------------------
def transforms():
    from fugaxml.preprocessing import (FeatureHasher, Imputer, MinMaxScaler, OneHotEncoder, RobustScaler, RollingQuantiles, RollingVariance,
                                       SelectKBest, StandardScaler, VarianceThreshold)
    from fugaxml.stream import Schema

    rng = np.random.default_rng(0)
    n, d = 100_000, 20
    X = np.column_stack([rng.normal(size=(n, d)), rng.integers(0, 10, size=(n, 2)).astype(float)])
    y = rng.integers(3, size=n)
    names = [f"v{i}" for i in range(d)]
    schema = Schema(names + ["k0", "k1"], ["a", "b", "c"], {"k0": [str(i) for i in range(10)], "k1": [str(i) for i in range(10)]})
    cases = {
        "StandardScaler": lambda: StandardScaler(schema),
        "MinMaxScaler": lambda: MinMaxScaler(schema),
        "MinMaxScaler(window_size=1000)": lambda: MinMaxScaler(schema, 1000),
        "RobustScaler(window_size=1000)": lambda: RobustScaler(schema, 1000),
        "RobustScaler(window_size=100)": lambda: RobustScaler(schema, 100),
        "RollingVariance(20 columns, 100)": lambda: RollingVariance(schema, names, 100),
        "RollingQuantiles(20 columns, 100, 3 quantiles)": lambda: RollingQuantiles(schema, names, 100),
        "RollingQuantiles(20 columns, 1000, 3 quantiles)": lambda: RollingQuantiles(schema, names, 1000),
        "OneHotEncoder": lambda: OneHotEncoder(schema),
        "FeatureHasher(64)": lambda: FeatureHasher(schema, 64),
        "Imputer": lambda: Imputer(schema),
        "VarianceThreshold": lambda: VarianceThreshold(schema),
        "SelectKBest(5), update and learn_target": lambda: SelectKBest(schema, 5),
    }
    for name, build in cases.items():
        best = float("inf")
        for _ in range(3):
            transform = build()
            start = time.perf_counter()
            if hasattr(transform, "learn_target"):
                for x, target in zip(X, y):
                    transform.update(x)
                    transform.learn_target(x, target)
            else:
                for x in X:
                    transform.update(x)
            best = min(best, time.perf_counter() - start)
        write({"part": "transforms", "transform": name, "columns": d + 2, "instances": n, "microseconds_per_update": round(1e6 * best / n, 3)})
    hasher = FeatureHasher(schema, 64)
    record = {**{name: 1.5 for name in names}, "k0": "3", "k1": "never seen"}
    start = time.perf_counter()
    for _ in range(20_000):
        hasher.transform_record(record)
    write({"part": "transforms", "transform": "FeatureHasher(64).transform_record, 22 entries", "columns": 22, "instances": 20_000,
           "microseconds_per_update": round(1e6 * (time.perf_counter() - start) / 20_000, 3)})


# -- selection and hashing ---------------------------------------------------------------------------------------
def selection():
    from fugaxml.classifier import KNN, HoeffdingTree, NaiveBayes
    from fugaxml.evaluation import prequential_evaluation
    from fugaxml.preprocessing import FeatureHasher, OneHotEncoder, Pipeline, SelectKBest, StandardScaler
    from fugaxml.stream import NumpyStream, Schema

    def run(stream, learner):
        stream.restart()
        start = time.perf_counter()
        accuracy = prequential_evaluation(stream, learner).cumulative.accuracy()
        return round(accuracy, 3), round(time.perf_counter() - start, 3)

    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        n = 20_000
        y = rng.integers(2, size=n)
        X = rng.normal(size=(n, 50))
        informative = rng.choice(50, 5, replace=False)
        X[:, informative] += 1.0 * (2 * y[:, None] - 1) * rng.uniform(0.5, 1.0, 5)
        stream = NumpyStream(X, y)
        schema = stream.get_schema()

        def knn(s):
            return KNN(s, k=5, window_size=1000)

        for name, learner in (("kNN", knn(schema)), ("StandardScaler, kNN", Pipeline(schema, StandardScaler, knn)),
                              ("StandardScaler, SelectKBest(5), kNN", Pipeline(schema, StandardScaler, lambda s: SelectKBest(s, 5), knn)),
                              ("StandardScaler, SelectKBest(10), kNN", Pipeline(schema, StandardScaler, lambda s: SelectKBest(s, 10), knn)),
                              ("NaiveBayes", NaiveBayes(schema)), ("SelectKBest(5), NaiveBayes", Pipeline(schema, lambda s: SelectKBest(s, 5), NaiveBayes))):
            accuracy, seconds = run(stream, learner)
            found = None
            if isinstance(learner, Pipeline) and any(isinstance(t, SelectKBest) for t in learner.transforms):
                chosen = next(t for t in learner.transforms if isinstance(t, SelectKBest)).selected
                found = len({f"attrib_{i}" for i in informative} & set(chosen))
            write({"part": "selection", "seed": seed, "model": name, "instances": n, "columns": 50, "informative": 5, "accuracy": accuracy,
                   "seconds": seconds, "informative_selected": found})

        # Three nominal columns of 200 categories each; the class depends on the category of the first two.
        categories = [str(i) for i in range(200)]
        K = rng.integers(200, size=(n, 3)).astype(float)
        weight = rng.normal(size=(2, 200))
        target = (weight[0][K[:, 0].astype(int)] + weight[1][K[:, 1].astype(int)] + 0.3 * rng.normal(size=n) > 0).astype(int)
        nominal = Schema(["k0", "k1", "k2"], ["0", "1"], {name: categories for name in ("k0", "k1", "k2")})
        from fugaxml.stream import IterableStream
        rows = [(K, target)]
        for name, build in (("OneHotEncoder (600 columns), NaiveBayes", lambda: Pipeline(nominal, OneHotEncoder, NaiveBayes)),
                            *((f"FeatureHasher({width}), NaiveBayes", lambda width=width: Pipeline(nominal, lambda s: FeatureHasher(s, width), NaiveBayes))
                              for width in (32, 128, 512)),
                            ("NaiveBayes on the categories", lambda: NaiveBayes(nominal)),
                            ("HoeffdingTree on the categories", lambda: HoeffdingTree(nominal))):
            accuracy, seconds = run(IterableStream(nominal, rows), build())
            write({"part": "hashing", "seed": seed, "model": name, "instances": n, "categories": 600, "accuracy": accuracy, "seconds": seconds})


# -- adapters ----------------------------------------------------------------------------------------------------
def adapters():
    from pyod.models.iforest import IForest
    from pysad.models import HalfSpaceTrees as PySADHalfSpaceTrees
    from river import anomaly as river_anomaly
    from river import tree as river_tree
    from sklearn.linear_model import SGDClassifier

    from fugaxml.adapters import PyODDetector, PySADDetector, RiverAnomalyDetector, RiverClassifier, SKLearnClassifier
    from fugaxml.anomaly import HalfSpaceTrees, OnlineIsolationForest
    from fugaxml.classifier import HoeffdingTree
    from fugaxml.core import Instance
    from fugaxml.evaluation import prequential_evaluation, prequential_evaluation_anomaly
    from fugaxml.stream import NumpyStream

    rng = np.random.default_rng(0)
    n = 20_000
    X = rng.normal(size=(n, 10))
    y = (X[:, 0] * X[:, 1] + X[:, 2] > 0).astype(int)
    stream = NumpyStream(X, y)
    schema = stream.get_schema()
    names = schema.feature_names

    def timed(learner):
        stream.restart()
        start = time.perf_counter()
        results = prequential_evaluation(stream, learner)
        return round(results.cumulative.accuracy(), 2), round(1e6 * (time.perf_counter() - start) / n, 2)

    # River: its own loop, with the dicts built as the adapter builds them.
    model, right = river_tree.HoeffdingTreeClassifier(), 0
    start = time.perf_counter()
    for x, target in zip(X, y):
        record = dict(zip(names, x.tolist()))
        right += model.predict_one(record) == target
        model.learn_one(record, int(target))
    own = round(1e6 * (time.perf_counter() - start) / n, 2)
    write({"part": "adapters", "task": "classification", "model": "River HoeffdingTreeClassifier, its own loop", "accuracy": round(100 * right / n, 2), "microseconds_per_instance": own})
    for name, learner in (("River HoeffdingTreeClassifier, RiverClassifier", RiverClassifier(schema, river_tree.HoeffdingTreeClassifier())),
                          ("FugaxML HoeffdingTree", HoeffdingTree(schema))):
        accuracy, cost = timed(learner)
        write({"part": "adapters", "task": "classification", "model": name, "accuracy": accuracy, "microseconds_per_instance": cost})

    model, right = SGDClassifier(random_state=0), 0
    start = time.perf_counter()
    for i, (x, target) in enumerate(zip(X, y)):
        right += bool(i) and model.predict(x[None, :])[0] == target
        model.partial_fit(x[None, :], [target], classes=[0, 1])
    write({"part": "adapters", "task": "classification", "model": "scikit-learn SGDClassifier, its own loop", "accuracy": round(100 * right / n, 2),
           "microseconds_per_instance": round(1e6 * (time.perf_counter() - start) / n, 2)})
    for name, learner in (("scikit-learn SGDClassifier, SKLearnClassifier", SKLearnClassifier(schema, SGDClassifier(random_state=0))),
                          ("scikit-learn SGDClassifier, SKLearnClassifier(batch_size=32)", SKLearnClassifier(schema, SGDClassifier(random_state=0), 32))):
        accuracy, cost = timed(learner)
        write({"part": "adapters", "task": "classification", "model": name, "accuracy": accuracy, "microseconds_per_instance": cost})

    A = rng.random(size=(n, 6))
    labels = (rng.random(n) < 0.01).astype(int)
    A[labels == 1] = A[labels == 1] * 0.15 + 0.9
    stream = NumpyStream(A, labels)
    schema = stream.get_schema()

    def scored(detector):
        stream.restart()
        start = time.perf_counter()
        results = prequential_evaluation_anomaly(stream, detector)
        return round(results.cumulative.auc(), 4), round(1e6 * (time.perf_counter() - start) / n, 2)

    np.random.seed(0)
    model = PySADHalfSpaceTrees(feature_mins=np.zeros(6), feature_maxes=np.ones(6))
    start = time.perf_counter()
    for x in A:
        model.score_partial(x)
        model.fit_partial(x)
    write({"part": "adapters", "task": "anomaly", "model": "PySAD HalfSpaceTrees, its own loop", "auc": None,
           "microseconds_per_instance": round(1e6 * (time.perf_counter() - start) / n, 2)})
    np.random.seed(0)
    for name, build in (("PySAD HalfSpaceTrees, PySADDetector", lambda: PySADDetector(schema, PySADHalfSpaceTrees(feature_mins=np.zeros(6), feature_maxes=np.ones(6)))),
                        ("River HalfSpaceTrees, RiverAnomalyDetector", lambda: RiverAnomalyDetector(schema, river_anomaly.HalfSpaceTrees(seed=1))),
                        ("PyOD IForest, PyODDetector(1000, 250)", lambda: PyODDetector(schema, IForest(random_state=0), 1000, 250)),
                        ("PyOD IForest, PyODDetector(1000, 1000)", lambda: PyODDetector(schema, IForest(random_state=0), 1000, 1000)),
                        ("FugaxML HalfSpaceTrees", lambda: HalfSpaceTrees(schema)),
                        ("FugaxML OnlineIsolationForest", lambda: OnlineIsolationForest(schema))):
        auc, cost = scored(build())
        write({"part": "adapters", "task": "anomaly", "model": name, "auc": auc, "microseconds_per_instance": cost})


if __name__ == "__main__":
    if sys.argv[1] == "read_one":
        read_one(sys.argv[2], sys.argv[3])
    else:
        {"sources": sources, "transforms": transforms, "selection": selection, "adapters": adapters}[sys.argv[1]]()
