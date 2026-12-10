"""Tabular foundation models as online in-context learners
(docs/reports/2026-12-10-foundation-tabular.md):

    python docs/reports/foundation/bench_tabular.py [device] [dataset ...]   # writes results_tabular.json

Needs `pip install tabicl tabpfn "scikit-learn<1.10"`. 10,000 instances of
each stream, test-then-train in blocks of 32: a block is predicted with the
context as it was before the block, then its labels are learned. The
baselines predict and learn instance by instance.

The streams are cut from the files of benchmarks/ (see benchmarks/compare.py):
the first 10,000 rows of electricity and covtype, and rows 45,000 to 55,000
of SEA, which has an abrupt drift at row 50,000 (5,000 here).
"""
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
DATA = os.path.join(HERE, ".scratch", "tabular")
SOURCES = {"electricity": ("benchmarks/data/real/electricity.arff", 0), "covtype": ("benchmarks/data/real/covtype.arff", 0),
           "sea": ("benchmarks/data/sea.arff", 45_000)}
N, BLOCK, CONTEXT = 10_000, 32, 1000
DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cuda"

from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree  # noqa: E402
from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import OnlineInContextLearner  # noqa: E402
from fugaxml.foundation.replay import ReservoirReplay  # noqa: E402
from fugaxml.stream import NumpyStream, stream_from_file  # noqa: E402


def load(name):
    path = os.path.join(DATA, name + ".npz")
    if not os.path.exists(path):
        source, start = SOURCES[name]
        rows = list(itertools.islice(iter(stream_from_file(os.path.join(ROOT, source))), start, start + N))
        os.makedirs(DATA, exist_ok=True)
        np.savez_compressed(path, X=np.array([np.array(i.x) for i in rows]), y=np.array([i.y_index for i in rows]))
    data = np.load(path)
    return data["X"], data["y"].astype(np.int64)


def tabicl():
    from tabicl import TabICLClassifier
    return TabICLClassifier(device=DEVICE)


def tabpfn():
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=DEVICE)


def in_context(schema, X, y, estimator, **options):
    learner = OnlineInContextLearner(schema, estimator(), refit_every=BLOCK, **options)
    instances, hits = list(NumpyStream(X, y)), []
    for start in range(0, len(y), BLOCK):
        hits.extend(learner.predict_batch(X[start:start + BLOCK]) == y[start:start + BLOCK])
        for instance in instances[start:start + BLOCK]:
            learner.train(instance)
    return np.array(hits), {k: learner.telemetry[k] for k in ("fits", "fit_seconds", "predict_seconds", "drifts")} | {"detections_at": [e["instance"] for e in learner.events]}


def baseline(schema, X, y, build):
    learner, hits = build(schema), []
    for instance in NumpyStream(X, y):
        hits.append(learner.predict(instance) == instance.y_index)
        learner.train(instance)
    return np.array(hits), {}


if __name__ == "__main__":
    out = os.path.join(HERE, "results_tabular.json")
    results = json.load(open(out)) if os.path.exists(out) else {}
    for name in sys.argv[2:] or list(SOURCES):
        X, y = load(name)
        schema = NumpyStream(X, y).get_schema()
        results[name] = {"instances": len(y), "features": X.shape[1], "classes": int(y.max() + 1), "runs": {}}
        for label, run in [
            ("Hoeffding Tree", lambda: baseline(schema, X, y, HoeffdingTree)),
            ("Adaptive Random Forest, 10 trees", lambda: baseline(schema, X, y, lambda s: AdaptiveRandomForestClassifier(s, ensemble_size=10))),
            ("TabICL, newest 1,000", lambda: in_context(schema, X, y, tabicl, context_size=CONTEXT)),
            ("TabICL, newest 250", lambda: in_context(schema, X, y, tabicl, context_size=250)),
            ("TabICL, reservoir of 1,000", lambda: in_context(schema, X, y, tabicl, context=ReservoirReplay(CONTEXT))),
            ("TabICL, newest 1,000 + ADWIN", lambda: in_context(schema, X, y, tabicl, context_size=CONTEXT, detector=ADWIN())),
            ("TabICL, reservoir of 1,000 + ADWIN", lambda: in_context(schema, X, y, tabicl, context=ReservoirReplay(CONTEXT), detector=ADWIN())),
            ("TabPFN v2, newest 1,000", lambda: in_context(schema, X, y, tabpfn, context_size=CONTEXT)),
        ]:
            start = time.perf_counter()
            hits, extra = run()
            results[name]["runs"][label] = {"accuracy": 100 * float(hits.mean()), "last_half": 100 * float(hits[N // 2:].mean()),
                                            "after_middle_500": 100 * float(hits[N // 2:N // 2 + 500].mean()),
                                            "seconds": time.perf_counter() - start, **extra}
            print(name, label, json.dumps(results[name]["runs"][label], default=float), flush=True)
            json.dump(results, open(out, "w"), indent=1, default=float)
