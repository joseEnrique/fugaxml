"""Classification of series with missing values: the model's mask with
pooling over observed positions, against forward filling
(docs/reports/2026-12-11-foundation-missing-embeddings.md):

    python docs/reports/foundation/bench_missing_embeddings.py DEVICE OUT.json

3,000 shuffled series of ECG5000 and of ElectricDevices (UCR archive), with
values removed at random or in one run per series. A frozen encoder with an
Adaptive Random Forest of 10 trees on its embeddings, test-then-train.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_real import load as load_ucr  # noqa: E402

from fugaxml.classifier import AdaptiveRandomForestClassifier  # noqa: E402
from fugaxml.evaluation import prequential_evaluation  # noqa: E402
from fugaxml.foundation import FoundationModel  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

DEVICE, OUT = sys.argv[1], sys.argv[2]
MODELS = ["amazon/chronos-t5-tiny", "amazon/chronos-bolt-tiny", "autogluon/chronos-2-small", "amazon/chronos-3-tiny"]


def holes(X, kind, share, seed=0):
    """A copy of X with `share` of each series missing: single values at random, or one run."""
    rng, X = np.random.default_rng(seed), X.copy()
    n, length = X.shape
    if kind == "at random":
        gone = rng.random(X.shape) < share
        gone[np.arange(n), rng.integers(0, length, n)] = False  # every series keeps a value
    else:
        run = int(round(share * length))
        starts = rng.integers(0, length - run + 1, n)
        gone = (np.arange(length)[None, :] >= starts[:, None]) & (np.arange(length)[None, :] < starts[:, None] + run)
    X[gone] = np.nan
    return X


def accuracy(E, y):
    stream = NumpyStream(E, y)
    learner = AdaptiveRandomForestClassifier(stream.get_schema(), ensemble_size=10, random_seed=1)
    return prequential_evaluation(stream, learner).cumulative.accuracy()


def ffill_keeping_length(X):
    """Forward fill that keeps every series whole: values before the first observed one take that first value."""
    last = np.maximum.accumulate(np.where(~np.isnan(X), np.arange(X.shape[1]), -1), axis=1)
    first = np.argmax(~np.isnan(X), axis=1)
    return np.take_along_axis(X, np.where(last < 0, first[:, None], last), axis=1)


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__}
    for dataset in ("ECG5000", "ElectricDevices"):
        X, y = load_ucr(dataset)
        order = np.random.default_rng(0).permutation(len(y))[:3000]
        X, y = X[order], np.unique(y[order], return_inverse=True)[1]
        for model_id in MODELS:
            model = FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE)
            cases = [("complete", None, 0.0)] + [(kind, kind, share) for kind in ("at random", "one run") for share in (0.1, 0.3, 0.5)]
            for name, kind, share in cases:
                key = f"{dataset} | {model_id} | {name} | {share}"
                if key in results:
                    continue
                start = time.perf_counter()
                if kind is None:
                    results[key] = {"complete": accuracy(model.embed(X), y)}
                else:
                    H = holes(X, kind, share)
                    # rows are embedded one length at a time; "ffill" cuts a row before its first observed value
                    results[key] = {"mask": accuracy(model.embed(H, missing="mask"), y),
                                    "ffill": accuracy(model.embed(list(H), missing="ffill"), y),
                                    "ffill, first value carried back": accuracy(model.embed(ffill_keeping_length(H)), y)}
                results[key]["seconds"] = time.perf_counter() - start
                print(key, {k: round(v, 2) for k, v in results[key].items()}, flush=True)
                json.dump(results, open(OUT, "w"), indent=1)
