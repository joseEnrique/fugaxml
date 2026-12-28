"""Time and size of a session checkpoint; one JSON line per case. Runs with any version from 0.7.

    python docs/reports/reliability/bench_checkpoint.py FOLDER
"""
import json
import os
import shutil
import statistics
import sys
import time

import numpy as np

import fugaxml
from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree
from fugaxml.core import Instance
from fugaxml.evaluation import DelayedLabels
from fugaxml.preprocessing import Imputer, Pipeline, StandardScaler
from fugaxml.stream import Schema

SCHEMA = Schema([f"f{i}" for i in range(10)], ["a", "b"])


def session(learner, waiting, n=20_000):
    out, rng = DelayedLabels(learner, SCHEMA, max_pending=waiting, deduplicate=5_000, hold_labels=5_000), np.random.default_rng(0)
    X = rng.normal(size=(n, 10))
    y = (X[:, 0] * X[:, 1] + X[:, 2] > 0).astype(int)
    for i in range(n):
        out.predict(i, Instance.from_array(SCHEMA, X[i]))
        if i >= waiting:
            out.label(i - waiting, int(y[i - waiting]))
    return out


def size(folder):
    return sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(folder) for name in names)


if __name__ == "__main__":
    folder = sys.argv[1]
    cases = {
        "pipeline with a Hoeffding tree, 500 waiting": lambda: session(Pipeline(SCHEMA, Imputer, StandardScaler, HoeffdingTree), 500),
        "pipeline with a Hoeffding tree, 5,000 waiting": lambda: session(Pipeline(SCHEMA, Imputer, StandardScaler, HoeffdingTree), 5_000),
        "adaptive random forest of 10 trees, 5,000 waiting": lambda: session(AdaptiveRandomForestClassifier(SCHEMA, ensemble_size=10, random_seed=1), 5_000),
    }
    variants = [("", {})] if fugaxml.__version__ < "0.9" else [("", {}), (", keep_previous=False", {"keep_previous": False})]
    for name, build in cases.items():
        built = build()
        for label, options in variants:
            shutil.rmtree(folder, ignore_errors=True)
            saves, restores = [], []
            for _ in range(30):
                start = time.perf_counter()
                built.save_checkpoint(os.path.join(folder, "s"), position=1, **options)
                saves.append(time.perf_counter() - start)
            for _ in range(10):
                start = time.perf_counter()
                DelayedLabels.from_checkpoint(os.path.join(folder, "s"))
                restores.append(time.perf_counter() - start)
            print(json.dumps({"fugaxml": fugaxml.__version__, "case": name + label, "save_ms": round(1000 * statistics.median(saves), 2),
                              "save_ms_p90": round(1000 * sorted(saves)[26], 2), "restore_ms": round(1000 * statistics.median(restores), 2),
                              "checkpoint_bytes": size(os.path.join(folder, "s")), "disk_bytes": size(folder)}), flush=True)
    shutil.rmtree(folder, ignore_errors=True)
