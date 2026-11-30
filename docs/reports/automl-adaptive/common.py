"""Shared helpers of the automl2 experiment scripts.

Timing: `wall_s` / `cpu_s` are the values measured by each library's own
`prequential_evaluation` (stream reading + test-then-train loop; model
construction excluded). Both libraries read the same ARFF files.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path(os.environ.get("R", Path(__file__).resolve().parents[3]))
ELEC = str(R / "benchmarks/data/real/electricity.arff")
SETTINGS = str(HERE / "configs/settings_autoclass.json")
ENHANCED = str(HERE / "configs/enhanced_autoclass_config.json")
DATA = HERE / "data"
RAW = Path(os.environ.get("RAW_DIR", HERE / "raw"))

FIELDS = ["experiment", "stream", "method", "library", "seed", "instances", "metric", "value", "wall_s", "cpu_s",
          "n_jobs", "note"]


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


def append(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in FIELDS})


def log(*a):
    print(*a, file=sys.stderr, flush=True)
