"""Time and quality of the anomaly detectors, before and after the 2026-12-22 speed work.

    python bench_speed.py LABEL OUT.jsonl      # LABEL names the build that is installed ("before", "after")

Run once in an environment with each build. Same data and parameters as the
PySAD comparison (http, shuttle, covtype; 20,000 instances each, scaled to
[0, 1]; seeds 0, 1, 2), one run at a time. For each detector: the scores
through three routes (score and train in two calls; `score_then_train`, if
the build has it; one block), their checksum, ROC AUC and PR-AUC from
instance 1,000 on, and microseconds per instance. If PySAD with its
compiled engine is installed it is timed too, in the same process.
"""
import hashlib
import json
import sys
import time

import numpy as np
from sklearn.datasets import fetch_covtype, fetch_kddcup99, fetch_openml
from sklearn.metrics import average_precision_score, roc_auc_score

from fugaxml import anomaly
from fugaxml.core import Instance
from fugaxml.stream import Schema

N, SEEDS, WARM = 20_000, (0, 1, 2), 1_000


def data(name):
    if name == "http":
        d = fetch_kddcup99(subset="http", percent10=True)
        X, y = d.data.astype(float), (d.target != b"normal.").astype(int)
    elif name == "shuttle":
        d = fetch_openml(data_id=40685, as_frame=False)
        target = d.target.astype(float).astype(int)
        keep = target != 4
        X, y = d.data[keep].astype(float), (target[keep] != 1).astype(int)
    else:
        d = fetch_covtype()
        keep = np.isin(d.target, (2, 4))
        X, y = d.data[keep][:, :10].astype(float), (d.target[keep] == 4).astype(int)
    order = np.random.default_rng(0).permutation(len(X))[:N]
    X, y = X[order], y[order]
    low, high = X.min(axis=0), X.max(axis=0)
    return np.ascontiguousarray((X - low) / np.where(high > low, high - low, 1.0)), y


def detector(name, schema, seed):
    return {"HalfSpaceTrees": lambda: anomaly.HalfSpaceTrees(schema, random_seed=seed, window_size=250, number_of_trees=25, max_depth=15),
            "IForestASD": lambda: anomaly.IForestASD(schema, window_size=2048, n_trees=100, sample_size=256, random_state=seed),
            "LODA": lambda: anomaly.Loda(schema, n_projections=100, window_size=256, max_bins=10, random_state=seed),
            "LODA, automatic bins": lambda: anomaly.Loda(schema, n_projections=100, window_size=256, random_state=seed),
            "RobustRandomCutForest": lambda: anomaly.RobustRandomCutForest(schema, tree_size=256, n_trees=100, random_state=seed),
            "RSHash": lambda: anomaly.RSHash(schema, m=100, w=1, s=1000, p=10000, seed=seed),
            "RSHash, defaults": lambda: anomaly.RSHash(schema, seed=seed)}[name]()


def pysad_detector(name, d, seed):
    from pysad import models

    low, high = np.zeros(d), np.ones(d)
    return {"HalfSpaceTrees": lambda: models.HalfSpaceTrees(low, high, window_size=250, num_trees=25, max_depth=15, random_state=seed),
            "LODA": lambda: models.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=seed),
            "RobustRandomCutForest": lambda: models.RobustRandomCutForest(num_trees=100, tree_size=256, random_state=seed),
            "RSHash": lambda: models.RSHash(low, high, num_components=100, num_hash_fns=1, hash_range=10000, random_state=seed)}[name]()


def timed(f):
    start = time.perf_counter()
    scores = np.asarray(f(), dtype=float)
    return scores, time.perf_counter() - start


if __name__ == "__main__":
    label, out = sys.argv[1], sys.argv[2]
    try:
        import pysad._kernels as kernels

        kernels.set_backend("rust")
        with_pysad = True
    except Exception:
        with_pysad = False
    with open(out, "a") as f:
        for dataset in ("http", "shuttle", "covtype"):
            X, y = data(dataset)
            schema = Schema([f"f{i}" for i in range(X.shape[1])], ["0", "1"])
            for name in ("HalfSpaceTrees", "IForestASD", "LODA", "LODA, automatic bins", "RobustRandomCutForest", "RSHash", "RSHash, defaults"):
                for seed in SEEDS:
                    def two_calls():
                        m, s = detector(name, schema, seed), []
                        for x in X:
                            instance = Instance.from_array(schema, x)
                            s.append(m.score_instance(instance))
                            m.train(instance)
                        return s

                    def one_call():
                        m = detector(name, schema, seed)
                        return [m.score_then_train(Instance.from_array(schema, x)) for x in X]

                    routes = {"two calls": two_calls, "one block": lambda: detector(name, schema, seed).native.score_then_learn(X)}
                    if hasattr(anomaly.AnomalyDetector, "score_then_train"):
                        routes["score_then_train"] = one_call
                    row = {"build": label, "dataset": dataset, "detector": name, "seed": seed}
                    for route, run in routes.items():
                        scores, seconds = timed(run)
                        row[route] = {"microseconds": round(1e6 * seconds / N, 2), "checksum": hashlib.sha256(scores.tobytes()).hexdigest()[:16],
                                      "roc_auc": round(float(roc_auc_score(y[WARM:], scores[WARM:])), 4),
                                      "pr_auc": round(float(average_precision_score(y[WARM:], scores[WARM:])), 4)}
                    if with_pysad and name in ("HalfSpaceTrees", "LODA", "RobustRandomCutForest", "RSHash"):
                        np.random.seed(seed)
                        m = pysad_detector(name, X.shape[1], seed)
                        _, seconds = timed(lambda: [m.fit_score_partial(x) for x in X])
                        row["pysad with kernels"] = {"microseconds": round(1e6 * seconds / N, 2)}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(row, flush=True)
