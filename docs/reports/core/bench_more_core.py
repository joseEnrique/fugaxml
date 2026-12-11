"""Regression in blocks and reading a multi-label CSV file
(docs/reports/2026-12-11-rust-core.md):

    python docs/reports/core/bench_more_core.py DATA_DIR OUT.json PREDICTIONS.npz

Regression: 100,000 instances, 10 numeric features, a target whose rule
changes at the middle; `prequential_evaluation(..., batch_size=n)`. CSV:
Scene and TMC2007-500 of DATA_DIR written as CSV, then read back. Every
prediction and every value read is written to PREDICTIONS.npz. Seconds are
the best of three runs.
"""
import json
import os
import sys
import tempfile
import time

import numpy as np

from fugaxml.evaluation import prequential_evaluation
from fugaxml.multilabel import multilabel_stream_from_file
from fugaxml.regressor import FIMTDD, AdaptiveRandomForestRegressor, KNNRegressor, TargetMean
from fugaxml.stream import NumpyStream

DATA, OUT, PREDICTIONS = sys.argv[1:4]
REGRESSORS = {"TargetMean": lambda s: TargetMean(s), "FIMTDD": lambda s: FIMTDD(s), "KNNRegressor": lambda s: KNNRegressor(s),
              "AdaptiveRandomForestRegressor of 10": lambda s: AdaptiveRandomForestRegressor(s, ensemble_size=10)}

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100_000, 10))
    y = 2 * X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(0, 0.1, len(X))
    y[50_000:] = -y[50_000:]
    results, kept = {}, {}
    for name, build in REGRESSORS.items():
        n = 20_000 if name == "KNNRegressor" else len(y)
        for batch in (10, 100, 1000):
            seconds = []
            for _ in range(3):
                stream = NumpyStream(X[:n], y[:n], target_type="numeric")
                start = time.perf_counter()
                r = prequential_evaluation(stream, build(stream.get_schema()), batch_size=batch, store_predictions=True, window_size=1000)
                seconds.append(time.perf_counter() - start)
            key = f"{name} | blocks of {batch}"
            results[key] = {"instances": n, "rmse": r.cumulative.rmse(), "mae": r.cumulative.mae(), "r2": r.cumulative.r2(),
                            "windowed_rmse_mean": float(np.mean(r.windowed.rmse())), "seconds": min(seconds)}
            kept[key] = np.asarray(r.predictions(), dtype=np.float64)
            print(key, {k: round(v, 4) for k, v in results[key].items()}, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        for file, n_labels in (("Scene.arff", 6), ("A-TMC7-REDU-X2-500.arff", 22)):
            source = multilabel_stream_from_file(os.path.join(DATA, file), labels=-n_labels)
            rows = list(source)
            table = np.hstack([np.array([r.x for r in rows]), np.array([r.y_labels for r in rows])])
            schema = source.get_schema()
            path = os.path.join(folder, file.replace(".arff", ".csv"))
            np.savetxt(path, table, delimiter=",", header=",".join(list(schema.feature_names) + list(schema.label_names)), comments="", fmt="%.17g")
            seconds = []
            for _ in range(3):
                start = time.perf_counter()
                stream = multilabel_stream_from_file(path, labels=n_labels)
                seconds.append(time.perf_counter() - start)
            back = list(stream)
            key = f"read {file.replace('.arff', '.csv')}"
            results[key] = {"rows": len(back), "columns": table.shape[1], "megabytes": os.path.getsize(path) / 1e6, "seconds": min(seconds)}
            kept[key] = np.hstack([np.array([r.x for r in back]), np.array([r.y_labels for r in back])])
            kept[key + " names"] = np.array(list(stream.get_schema().feature_names) + list(stream.get_schema().label_names))
            assert np.array_equal(kept[key], table)
            print(key, {k: round(v, 3) for k, v in results[key].items()}, flush=True)
    json.dump(results, open(OUT, "w"), indent=1)
    np.savez_compressed(PREDICTIONS, **kept)
