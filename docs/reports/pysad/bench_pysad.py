"""The five anomaly detectors FugaxML shares with PySAD, on the same data, order and protocol.

    python bench_pysad.py OUT.jsonl [workers]

Each instance is scored, then learned from, through each library's public
per-instance call. Data: three scikit-learn outlier benchmarks, 20,000
instances each after a fixed shuffle, features scaled to [0, 1] with the
minimum and maximum of those 20,000 (both libraries get the same scaled
data; Half-Space Trees and RS-Hash need the range). Shared parameters are
set to the same values. Three seeds. One line of JSON per run.

PySAD is run twice: in pure Python ("pysad") and with its optional
compiled engine, the package pysad_kernels ("pysad+kernels"), for the
detectors that have one. A third argument limits the libraries run.
"""
import json
import multiprocessing
import sys
import time

import numpy as np

N, SEEDS, WARM = 20_000, (0, 1, 2), 1_000


def data(name):
    from sklearn.datasets import fetch_covtype, fetch_kddcup99, fetch_openml

    if name == "http":  # KDD Cup 99, http connections: attacks are the anomalies
        d = fetch_kddcup99(subset="http", percent10=True)
        X, y = d.data.astype(float), (d.target != b"normal.").astype(int)
    elif name == "shuttle":  # class 1 normal; class 4 dropped, the others anomalies (the usual outlier version)
        d = fetch_openml(data_id=40685, as_frame=False)
        target = d.target.astype(float).astype(int)
        keep = target != 4
        X, y = d.data[keep].astype(float), (target[keep] != 1).astype(int)
    else:  # covertype: class 2 normal, class 4 the anomalies, the 10 numeric features
        d = fetch_covtype()
        keep = np.isin(d.target, (2, 4))
        X, y = d.data[keep][:, :10].astype(float), (d.target[keep] == 4).astype(int)
    order = np.random.default_rng(0).permutation(len(X))[:N]
    X, y = X[order], y[order]
    low, high = X.min(axis=0), X.max(axis=0)
    return (X - low) / np.where(high > low, high - low, 1.0), y


def fugaxml_detector(name, d, seed):
    from fugaxml import anomaly
    from fugaxml.stream import Schema

    schema = Schema([f"f{i}" for i in range(d)], ["0", "1"])
    return {"HalfSpaceTrees": lambda: anomaly.HalfSpaceTrees(schema, random_seed=seed, window_size=250, number_of_trees=25, max_depth=15),
            "IForestASD": lambda: anomaly.IForestASD(schema, window_size=2048, n_trees=100, sample_size=256, random_state=seed),
            "LODA": lambda: anomaly.Loda(schema, n_projections=100, window_size=256, max_bins=10, random_state=seed),
            "RobustRandomCutForest": lambda: anomaly.RobustRandomCutForest(schema, tree_size=256, n_trees=100, random_state=seed),
            "RSHash": lambda: anomaly.RSHash(schema, m=100, w=1, s=1000, p=10000, seed=seed)}[name](), schema


def pysad_detector(name, d, seed):
    from pysad import models

    low, high = np.zeros(d), np.ones(d)
    return {"HalfSpaceTrees": lambda: models.HalfSpaceTrees(low, high, window_size=250, num_trees=25, max_depth=15, random_state=seed),
            "IForestASD": lambda: models.IForestASD(window_size=2048, random_state=seed),  # scikit-learn's forest: 100 trees of 256
            "LODA": lambda: models.LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=seed),
            "RobustRandomCutForest": lambda: models.RobustRandomCutForest(num_trees=100, tree_size=256, random_state=seed),
            "RSHash": lambda: models.RSHash(low, high, num_components=100, num_hash_fns=1, hash_range=10000, random_state=seed)}[name]()


def run(job):
    library, name, dataset, seed = job
    from sklearn.metrics import average_precision_score, roc_auc_score

    X, y = data(dataset)
    scores = np.zeros(len(X))
    try:
        if library == "fugaxml":
            from fugaxml.core import Instance

            model, schema = fugaxml_detector(name, X.shape[1], seed)
            start = time.perf_counter()
            for i, x in enumerate(X):
                instance = Instance.from_array(schema, x)
                scores[i] = model.score_instance(instance)
                model.train(instance)
        else:
            import pysad._kernels as kernels

            kernels.set_backend("rust" if library == "pysad+kernels" else "python")
            np.random.seed(seed)
            model = pysad_detector(name, X.shape[1], seed)
            start = time.perf_counter()
            for i, x in enumerate(X):
                scores[i] = model.fit_score_partial(x)
        seconds = time.perf_counter() - start
    except Exception as error:
        return {"library": library, "detector": name, "dataset": dataset, "seed": seed, "error": f"{type(error).__name__}: {error}"[:300]}
    missing = ~np.isfinite(scores)
    scores[missing] = np.nanmin(scores[~missing]) if (~missing).any() else 0.0  # no score: the least anomalous
    s, t = scores[WARM:], y[WARM:]
    return {"library": library, "detector": name, "dataset": dataset, "seed": seed, "instances": len(X), "features": X.shape[1],
            "anomalies %": round(100 * float(y.mean()), 3), "roc_auc": round(float(roc_auc_score(t, s)), 4),
            "pr_auc": round(float(average_precision_score(t, s)), 4), "seconds": round(seconds, 2),
            "microseconds per instance": round(1e6 * seconds / len(X), 1), "scores without a value": int(missing.sum())}


if __name__ == "__main__":
    out, workers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
    libraries = sys.argv[3].split(",") if len(sys.argv) > 3 else ("fugaxml", "pysad", "pysad+kernels")
    for name in ("http", "shuttle", "covtype"):
        X, y = data(name)  # downloads once, before the workers start
        print(name, X.shape, round(100 * y.mean(), 3), flush=True)
    jobs = [(library, name, dataset, seed) for dataset in ("http", "shuttle", "covtype") for name in
            ("HalfSpaceTrees", "IForestASD", "LODA", "RobustRandomCutForest", "RSHash") for library in libraries for seed in SEEDS]
    with multiprocessing.Pool(workers, maxtasksperchild=1) as pool, open(out, "a") as f:
        for row in pool.imap_unordered(run, jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(row, flush=True)
