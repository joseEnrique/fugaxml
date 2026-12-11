"""Time and predictions of evaluation in blocks (docs/reports/2026-12-11-rust-core.md):

    python docs/reports/core/bench_blocks_core.py OUT.json PREDICTIONS.npz

A stream of 100,000 instances with 10 numeric features and 3 classes whose
rule changes at the middle; `prequential_evaluation(..., batch_size=n)` with
five classifiers and three block sizes. Every prediction is written to
PREDICTIONS.npz. Seconds are the best of three runs.
"""
import json
import sys
import time

import numpy as np

from fugaxml.classifier import KNN, AdaptiveRandomForestClassifier, HoeffdingAdaptiveTree, HoeffdingTree, NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream

OUT, PREDICTIONS = sys.argv[1:3]
LEARNERS = {"NaiveBayes": lambda s: NaiveBayes(s), "HoeffdingTree": lambda s: HoeffdingTree(s), "HoeffdingAdaptiveTree": lambda s: HoeffdingAdaptiveTree(s),
            "KNN": lambda s: KNN(s), "AdaptiveRandomForest of 10": lambda s: AdaptiveRandomForestClassifier(s, ensemble_size=10)}

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100_000, 10))
    score = X[:, 0] + X[:, 1] * X[:, 2]
    y = np.digitize(score, [-0.5, 0.5])
    y[50_000:] = 2 - y[50_000:]
    results, predictions = {}, {}
    for name, build in LEARNERS.items():
        n = 20_000 if name == "KNN" else len(y)
        for batch in (10, 100, 1000):
            seconds = []
            for _ in range(3):
                stream = NumpyStream(X[:n], y[:n])
                start = time.perf_counter()
                r = prequential_evaluation(stream, build(stream.get_schema()), batch_size=batch, store_predictions=True, window_size=1000)
                seconds.append(time.perf_counter() - start)
            key = f"{name} | blocks of {batch}"
            results[key] = {"instances": n, "accuracy": r.cumulative.accuracy(), "kappa": r.cumulative.kappa(), "f1": r.cumulative.f1_score(),
                            "windowed_accuracy_mean": float(np.mean(r.windowed.accuracy())), "windows": len(r.windowed.accuracy()), "seconds": min(seconds)}
            predictions[key] = np.asarray(r.predictions())
            print(key, {k: round(v, 3) for k, v in results[key].items()}, flush=True)
    json.dump(results, open(OUT, "w"), indent=1)
    np.savez_compressed(PREDICTIONS, **predictions)
