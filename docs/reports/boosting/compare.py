"""Compare fugaxml with CapyMOA (prequential evaluation, same data).

usage: python results/compare.py ALGO [--n N] [--seeds S] [--datasets a,b] [--out file.csv]

ALGO is a key of ALGOS below. Classification runs on the six ARFF files of the
brief (first N rows); regression on synthetic streams (linear, friedman,
abrupt drift) generated with seeds 0..S-1. Randomised learners are also run
with random_seed 1..S. One CSV row per algorithm x data set x seed x metric.
"""
import argparse
import csv
import importlib
import os
import sys
import time

import numpy as np

R = os.environ.get("R", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
ARFF = {
    "rbf20": f"{R}/benchmarks/data/rbf20.arff",
    "sea": f"{R}/benchmarks/data/sea.arff",
    "mixed": f"{R}/benchmarks/data/mixed.arff",
    "electricity": f"{R}/benchmarks/data/real/electricity.arff",
    "covtype": f"{R}/benchmarks/data/real/covtype.arff",
    "airlines": f"{R}/benchmarks/data/real/airlines.arff",
}

# name -> (task, class name, kwargs, randomised)
ALGOS = {
    "sgt": ("clf", "StochasticGradientTree", {}, False),
    "sgt_reg": ("reg", "StochasticGradientTree", {}, False),
    "sgbt": ("clf", "StreamingGradientBoostedTrees", {}, True),
    "sgbt10": ("clf", "StreamingGradientBoostedTrees", {"boosting_iterations": 10}, True),
    "sgbt_sgt": ("clf", "StreamingGradientBoostedTrees",
                 {"boosting_iterations": 10, "base_learner": "trees.StochasticGradientTree"}, True),
    "sgbr": ("reg", "StreamingGradientBoostedRegression", {}, True),
}


def synth(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "linear":
        X = rng.uniform(-1, 1, size=(n, 5))
        y = X @ np.array([3.0, -2.0, 1.0, 0.5, 0.0]) + 0.1 * rng.normal(size=n)
    elif kind == "friedman":
        X = rng.uniform(0, 1, size=(n, 10))
        y = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4] + rng.normal(size=n)
    elif kind == "drift":
        X = rng.uniform(0, 1, size=(n, 10))
        a = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
        b = 10 * np.sin(np.pi * X[:, 5] * X[:, 6]) + 20 * (X[:, 7] - 0.5) ** 2 + 10 * X[:, 8] + 5 * X[:, 9]
        y = np.where(np.arange(n) < n // 2, a, b) + rng.normal(size=n)
    else:
        raise ValueError(kind)
    return X, y


def run_one(lib, task, cls, kw, data, n, seed, randomised):
    stream_mod = importlib.import_module(f"{lib}.stream")
    learner_mod = importlib.import_module(f"{lib}.{'classifier' if task == 'clf' else 'regressor'}")
    eval_mod = importlib.import_module(f"{lib}.evaluation")
    if task == "clf":
        stream = stream_mod.stream_from_file(ARFF[data])
    else:
        X, y = synth(data, n, seed)
        stream = stream_mod.NumpyStream(X, y, target_type="numeric")
    kw = dict(kw)
    if randomised:
        kw["random_seed"] = seed
    learner = getattr(learner_mod, cls)(stream.get_schema(), **kw)
    t = time.perf_counter()
    res = eval_mod.prequential_evaluation(stream, learner, max_instances=n, window_size=1000, store_predictions=True)
    el = time.perf_counter() - t
    preds = np.array([np.nan if p is None else p for p in res.predictions()], dtype=float)
    c = res.cumulative
    if task == "clf":
        metrics = {"accuracy": c.accuracy(), "kappa": c.kappa()}
    else:
        metrics = {"rmse": c.rmse(), "r2": c.r2()}
    return metrics, preds, el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("algo")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--libs", default="fugaxml,capymoa")
    ap.add_argument("--seed-start", type=int, default=1)
    a = ap.parse_args()
    task, cls, kw, randomised = ALGOS[a.algo]
    datasets = a.datasets.split(",") if a.datasets else (list(ARFF) if task == "clf" else ["linear", "friedman", "drift"])
    seeds = list(range(a.seed_start, a.seed_start + a.seeds)) if (randomised or task == "reg") else [0]
    out = a.out or os.path.join(os.path.dirname(__file__), f"{a.algo}.csv")
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["algo", "dataset", "n", "seed", "metric", "fugaxml", "capymoa", "time_fugaxml_s", "time_capymoa_s", "identical_predictions"])
        for d in datasets:
            for s in seeds:
                res = {}
                failed = {}
                for lib in a.libs.split(","):
                    try:
                        res[lib] = run_one(lib, task, cls, kw, d, a.n, s, randomised)
                    except Exception as e:  # noqa: BLE001  (MOA's FIMTDD fails on missing values)
                        failed[lib] = f"FAILED: {type(e).__name__}: {str(e)[:80]}"
                        print(lib, d, s, failed[lib], file=sys.stderr, flush=True)
                ours, theirs = res.get("fugaxml"), res.get("capymoa")
                same = ""
                if ours and theirs:
                    po, pt = ours[1], theirs[1]
                    m = min(len(po), len(pt))
                    if task == "clf":
                        same = float(np.mean((po[:m] == pt[:m]) | (np.isnan(po[:m]) & np.isnan(pt[:m]))))
                    else:
                        same = float(np.mean(np.isclose(po[:m], pt[:m], rtol=1e-9, atol=1e-9)))
                if not (ours or theirs):
                    continue
                for metric in (ours or theirs)[0]:
                    row = [a.algo, d, a.n, s, metric,
                           ours[0][metric] if ours else failed.get("fugaxml", ""),
                           theirs[0][metric] if theirs else failed.get("capymoa", ""),
                           round(ours[2], 3) if ours else "", round(theirs[2], 3) if theirs else "", same]
                    w.writerow(row)
                    f.flush()
                    print(*row, sep="\t", flush=True)


if __name__ == "__main__":
    main()
