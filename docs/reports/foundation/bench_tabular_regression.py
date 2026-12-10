"""Tabular foundation models as online in-context regressors, with and
without a drift detector (docs/reports/2026-12-10-foundation-tabular.md):

    python docs/reports/foundation/bench_tabular_regression.py [device]   # writes results_tabular_regression.json

Needs `pip install tabicl tabpfn "scikit-learn<1.10"`. 8,000 instances of
each stream through `prequential_evaluation(..., batch_size=32)`: every
learner, the baselines included, predicts a block of 32 before it learns any
of its targets.

Streams: the first 8,000 rows of California housing (scikit-learn downloads
it; no known drift) and Friedman's function 1 whose inputs swap roles at row
4,000 (an abrupt drift).
"""
import json
import os
import sys
import time

import numpy as np

from fugaxml.drift.detectors import ADWIN
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import OnlineInContextLearner
from fugaxml.foundation.replay import ReservoirReplay
from fugaxml.regressor import FIMTDD, AdaptiveRandomForestRegressor
from fugaxml.stream import NumpyStream

HERE = os.path.dirname(os.path.abspath(__file__))
N, BLOCK, CONTEXT = 8_000, 32, 1000
DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cuda"


def california():
    from sklearn.datasets import fetch_california_housing

    data = fetch_california_housing()
    return data.data[:N], data.target[:N]


def friedman(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(N, 10))
    f = lambda a, b, c, d, e: 10 * np.sin(np.pi * a * b) + 20 * (c - 0.5) ** 2 + 10 * d + 5 * e  # noqa: E731
    y = np.where(np.arange(N) < N // 2, f(*X[:, :5].T), f(*X[:, [3, 4, 1, 0, 2]].T)) + rng.normal(0, 1, N)
    return X, y


def tabicl():
    from tabicl import TabICLRegressor
    return TabICLRegressor(device=DEVICE)


def tabpfn():
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    return TabPFNRegressor.create_default_for_version(ModelVersion.V2, device=DEVICE)


if __name__ == "__main__":
    out = os.path.join(HERE, "results_tabular_regression.json")
    results = json.load(open(out)) if os.path.exists(out) else {}
    for name, (X, y) in {"california": california(), "friedman with a drift": friedman()}.items():
        schema = NumpyStream(X, y, target_type="numeric").get_schema()
        results.setdefault(name, {"instances": len(y), "features": X.shape[1], "runs": {}})
        in_context = lambda estimator, **options: OnlineInContextLearner(schema, estimator(), refit_every=BLOCK, **options)  # noqa: E731
        for label, build in [
            ("FIMT-DD", lambda: FIMTDD(schema)),
            ("Adaptive Random Forest, 10 trees", lambda: AdaptiveRandomForestRegressor(schema, ensemble_size=10)),
            ("TabICL, newest 1,000", lambda: in_context(tabicl, context_size=CONTEXT)),
            ("TabICL, newest 1,000 + ADWIN", lambda: in_context(tabicl, context_size=CONTEXT, detector=ADWIN())),
            ("TabICL, reservoir of 1,000", lambda: in_context(tabicl, context=ReservoirReplay(CONTEXT))),
            ("TabICL, reservoir of 1,000 + ADWIN", lambda: in_context(tabicl, context=ReservoirReplay(CONTEXT), detector=ADWIN())),
            ("TabPFN v2, newest 1,000", lambda: in_context(tabpfn, context_size=CONTEXT)),
            ("TabPFN v2, reservoir of 1,000 + ADWIN", lambda: in_context(tabpfn, context=ReservoirReplay(CONTEXT), detector=ADWIN())),
        ]:
            if label in results[name]["runs"]:
                continue
            learner, start = build(), time.perf_counter()
            r = prequential_evaluation(NumpyStream(X, y, target_type="numeric"), learner, batch_size=BLOCK, store_predictions=True, store_y=True)
            error = np.abs(r.predictions() - r.ground_truth_y())
            results[name]["runs"][label] = {
                "protocol": r.protocol, "mae": r.cumulative.mae(), "rmse": r.cumulative.rmse(), "r2": r.cumulative.r2(),
                "mae_after_middle_500": float(error[N // 2:N // 2 + 500].mean()), "mae_last_quarter": float(error[-N // 4:].mean()),
                "seconds": time.perf_counter() - start,
                "detections_at": [e["instance"] for e in getattr(learner, "events", [])],
                **({k: learner.telemetry[k] for k in ("fits", "fit_seconds", "predict_seconds")} if hasattr(learner, "telemetry") else {})}
            print(name, label, json.dumps(results[name]["runs"][label], default=float), flush=True)
            json.dump(results, open(out, "w"), indent=1, default=float)
