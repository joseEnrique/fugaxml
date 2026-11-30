"""Shared helpers of the AutoML comparison scripts (CapyMOA vs fugaxml).

Timing: `wall_s` / `cpu_s` are the values measured by each library's own
`prequential_evaluation` (stream reading + test-then-train loop; model
construction excluded). Both libraries read the same ARFF files.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path(os.environ.get("R", Path(__file__).resolve().parents[3]))
ELEC = str(R / "benchmarks/data/real/electricity.arff")
SETTINGS = str(HERE / "configs/settings_autoclass.json")
ENHANCED = str(HERE / "configs/enhanced_autoclass_config.json")
SEA_DRIFT = str(HERE / "data/sea_drift.arff")
AGRAWAL_DRIFT = str(HERE / "data/agrawal_drift.arff")

FIELDS = ["experiment", "stream", "method", "library", "seed", "instances", "accuracy", "wall_s", "cpu_s", "n_jobs", "note"]


def lib_modules(lib: str):
    """(classifier module, automl module, stream_from_file, prequential_evaluation)."""
    if lib == "capymoa":
        import capymoa.automl as automl
        import capymoa.classifier as clf
        from capymoa.evaluation import prequential_evaluation
        from capymoa.stream import stream_from_file
    else:
        import fugaxml.automl as automl
        import fugaxml.classifier as clf
        from fugaxml.evaluation import prequential_evaluation
        from fugaxml.stream import stream_from_file
    return clf, automl, stream_from_file, prequential_evaluation


def run(lib, stream, learner, max_instances, window_size):
    _, _, _, preq = lib_modules(lib)
    r = preq(stream, learner, max_instances=max_instances, window_size=window_size)
    acc = r.cumulative.accuracy() if lib == "fugaxml" else r["cumulative"].accuracy()
    wall, cpu = r["wallclock"], r["cpu_time"]
    return float(acc), float(wall), float(cpu)


def append(path: Path, rows: list[dict]):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in FIELDS})


def log(*a):
    print(*a, file=sys.stderr, flush=True)
