"""Measurements for the report on calibrators, thresholds and anomaly pipelines.

    python experiment.py scales | rules | drift | cost | overhead | spot     (results are appended to results.jsonl)

`scales`: three real datasets, four detectors, five calibrators, one rule
(value >= 0.99). `rules`: a synthetic stream with labelled incidents, the
alert rules against them. `drift`: the same stream, detectors with and
without `DriftAdaptiveDetector`. `cost`: time per score of each stage and of
a pipeline; `overhead`: the same with a fast detector. `spot`: SPOT's alarm rate on clean exponential scores.
"""
import functools
import json
import os
import sys
import time

import numpy as np

from fugaxml import _core, anomaly
from fugaxml.alerts import (
    AdaptiveThreshold, AlertCooldown, AnomalyEnsemble, AnomalyLikelihood, ConformalScoreCalibrator, ConsecutiveAnomalies,
    DriftAdaptiveDetector, DynamicThreshold, GaussianTailCalibrator, Hysteresis, QuantileThreshold, RollingQuantileCalibrator,
    SPOTProbabilityCalibrator, StaticThreshold, incident_metrics,
)
from fugaxml.core import Instance
from fugaxml.stream import NumpyStream

HERE = os.path.dirname(os.path.abspath(__file__))
DETECTORS = {
    "HalfSpaceTrees": anomaly.HalfSpaceTrees,
    "RobustRandomCutForest": anomaly.RobustRandomCutForest,
    "Loda": anomaly.Loda,
    "OnlineIsolationForest": anomaly.OnlineIsolationForest,
}


def write(row):
    with open(os.path.join(HERE, "results.jsonl"), "a") as out:
        out.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def real(name, n=50_000):
    """A real dataset in random order, scaled to [0, 1] (as in docs/reports/anomaly-speed/bench_speed.py)."""
    from sklearn.datasets import fetch_covtype, fetch_kddcup99, fetch_openml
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
    order = np.random.default_rng(0).permutation(len(X))[:n]
    X, y = X[order], y[order]
    low, high = X.min(axis=0), X.max(axis=0)
    return np.ascontiguousarray((X - low) / np.where(high > low, high - low, 1.0)), y


def incidents(seed, n=60_000, d=6, count=40, drift=True):
    """Six correlated sensors in [0, 1]; `count` incidents of 20 to 60 readings in which two sensors move away
    by 3 to 6 standard deviations; half way, with `drift`, every sensor changes level and spread for good."""
    rng = np.random.default_rng(seed)
    noise = np.zeros((n, d))
    step = rng.normal(size=(n, d))
    for t in range(1, n):
        noise[t] = 0.8 * noise[t - 1] + 0.6 * step[t]  # unit variance
    X = noise + np.sin(np.arange(n)[:, None] * 2 * np.pi / 500 + np.arange(d))
    y = np.zeros(n, dtype=int)
    starts = np.sort(rng.choice(np.arange(5_000, n - 100, 200), size=count, replace=False))
    for start in starts:
        length = rng.integers(20, 61)
        sensors = rng.choice(d, size=2, replace=False)
        X[start:start + length, sensors] += rng.uniform(3, 6) * rng.choice([-1, 1])
        y[start:start + length] = 1
    if drift:
        X[n // 2:] = X[n // 2:] * 1.5 + rng.uniform(1.5, 2.5, size=d) * rng.choice([-1, 1], size=d)
    return np.clip(X / 30 + 0.5, 0, 1), y


def schema_of(X):
    return NumpyStream(X, np.arange(len(X)) % 2).get_schema()


def raw_scores(detector, X):
    return np.asarray(detector.native.score_then_learn(X)) if hasattr(getattr(detector, "native", None), "score_then_learn") else \
        np.array([detector.score_then_train(Instance(detector.schema, x)) for x in X])


def scales():
    calibrators = {
        "ConformalScoreCalibrator": lambda: ConformalScoreCalibrator(1000),
        "RollingQuantileCalibrator": lambda: RollingQuantileCalibrator(1000),
        "GaussianTailCalibrator": lambda: GaussianTailCalibrator(1000),
        "AnomalyLikelihood": lambda: AnomalyLikelihood(),
        "SPOTProbabilityCalibrator": lambda: SPOTProbabilityCalibrator(q=1e-2, num_init=1000, level=0.95),
    }
    skip = 2_000
    for dataset in ("http", "shuttle", "covertype"):
        X, y = real(dataset)
        for name, make in DETECTORS.items():
            scores = raw_scores(make(schema_of(X)), X)
            normal = scores[skip:][y[skip:] == 0]
            row = {"part": "scales", "dataset": dataset, "detector": name, "anomalies": float(y.mean()), "auc": _core.auc(scores, y.astype(np.uint32)),
                   "score_median": float(np.median(normal)), "score_p99": float(np.quantile(normal, 0.99)), "score_max": float(scores.max())}
            for calibrator, build in calibrators.items():
                alerts = build().update_many(scores)[skip:] >= 0.99
                row[calibrator] = {"false_alert_rate": float(alerts[y[skip:] == 0].mean()), "recall": float(alerts[y[skip:] == 1].mean())}
            write(row)


def rules_of(schema):
    forest = lambda: anomaly.RobustRandomCutForest(schema)  # noqa: E731
    conformal = lambda: ConformalScoreCalibrator(2000)  # noqa: E731
    members = lambda: [make(schema) | ConformalScoreCalibrator(2000) for make in (anomaly.HalfSpaceTrees, anomaly.RobustRandomCutForest, anomaly.Loda)]  # noqa: E731
    return {
        "conformal >= 0.99": lambda: forest() | conformal() | StaticThreshold(0.99),
        "conformal >= 0.99, 3 in a row": lambda: forest() | conformal() | StaticThreshold(0.99) | ConsecutiveAnomalies(3),
        "conformal >= 0.99, 3 in a row, cooldown 200": lambda: forest() | conformal() | StaticThreshold(0.99) | ConsecutiveAnomalies(3) | AlertCooldown(200),
        "conformal, hysteresis 0.995 / 0.95": lambda: forest() | conformal() | Hysteresis(0.995, 0.95),
        "conformal, hysteresis 0.99 / 0.9, 3 in a row": lambda: forest() | conformal() | Hysteresis(0.99, 0.9) | ConsecutiveAnomalies(3),
        "conformal, hysteresis 0.99 / 0.9, 3 in a row, cooldown 200": lambda: forest() | conformal() | Hysteresis(0.99, 0.9) | ConsecutiveAnomalies(3) | AlertCooldown(200),
        "rolling quantile >= 0.99": lambda: forest() | RollingQuantileCalibrator(2000) | StaticThreshold(0.99),
        "QuantileThreshold(0.99)": lambda: forest() | QuantileThreshold(0.99, 2000),
        "AdaptiveThreshold(3)": lambda: forest() | AdaptiveThreshold(3.0, 2000),
        "AdaptiveThreshold(3), 3 in a row": lambda: forest() | AdaptiveThreshold(3.0, 2000) | ConsecutiveAnomalies(3),
        "Gaussian tail >= 0.999": lambda: forest() | GaussianTailCalibrator(2000) | StaticThreshold(0.999),
        "anomaly likelihood >= 0.99999": lambda: forest() | AnomalyLikelihood() | StaticThreshold(0.99999),
        "SPOT, q = 0.001": lambda: forest() | SPOTProbabilityCalibrator(q=1e-3) | StaticThreshold(1 - 1e-3),
        "DSPOT, q = 0.001, depth 50": lambda: forest() | SPOTProbabilityCalibrator(q=1e-3, depth=50) | StaticThreshold(1 - 1e-3),
        "DynamicThreshold": lambda: forest() | DynamicThreshold(),
        "ensemble (max of 3), >= 0.99, 3 in a row": lambda: AnomalyEnsemble(members(), "max") | StaticThreshold(0.99) | ConsecutiveAnomalies(3),
        "ensemble (mean of 3), conformal >= 0.99, 3 in a row": lambda: AnomalyEnsemble(members(), "mean") | conformal() | StaticThreshold(0.99) | ConsecutiveAnomalies(3),
        "ensemble (max of 3), hysteresis 0.99 / 0.9, 3 in a row": lambda: AnomalyEnsemble(members(), "max") | Hysteresis(0.99, 0.9) | ConsecutiveAnomalies(3),
        "ensemble (mean of 3), conformal, hysteresis 0.99 / 0.9, 3 in a row": lambda: AnomalyEnsemble(members(), "mean") | conformal() | Hysteresis(0.99, 0.9) | ConsecutiveAnomalies(3),
    }


def measured(alerts, y, skip):
    m = incident_metrics(alerts[skip:], y[skip:])
    return {k: m[k] for k in ("incidents", "detected", "incident_recall", "median_delay", "alert_instances", "alert_episodes", "false_alarm_episodes",
                              "episode_precision", "false_alarms_per_1000")}


def rules():
    for drift in (False, True):
        for seed in range(3):
            X, y = incidents(seed, drift=drift)
            for name, build in rules_of(schema_of(X)).items():
                model = build()
                if hasattr(model.detector, "native"):
                    scores, _, alerts = model.update_many(X)
                else:
                    schema = model.schema
                    alerts = np.array([model.update(Instance(schema, x)).alert for x in X])
                write({"part": "rules", "drift": drift, "seed": seed, "rule": name, **measured(alerts, y, 5_000)})


def drift():
    for seed in range(3):
        X, y = incidents(seed, drift=True)
        schema, half = schema_of(X), len(X) // 2
        for name, make in (("HalfSpaceTrees", anomaly.HalfSpaceTrees), ("Loda", anomaly.Loda), ("RobustRandomCutForest", anomaly.RobustRandomCutForest),
                           ("OnlineIsolationForest (no window)", functools.partial(anomaly.OnlineIsolationForest, window_size=None))):
            for adaptive in (False, True):
                detector = DriftAdaptiveDetector(schema, make, warm_up=1000) if adaptive else make(schema)
                started = time.perf_counter()
                scores = np.array([detector.score_then_train(Instance(schema, x)) for x in X])
                seconds = time.perf_counter() - started
                alerts = (ConformalScoreCalibrator(2000) | StaticThreshold(0.99) | ConsecutiveAnomalies(3)).update_many(scores)[2]
                write({"part": "drift", "seed": seed, "detector": name, "adaptive": adaptive, "drifts": getattr(detector, "drifts", None), "seconds": seconds,
                       "auc_before": _core.auc(scores[5_000:half], y[5_000:half].astype(np.uint32)),
                       "auc_after": _core.auc(scores[half:], y[half:].astype(np.uint32)),
                       "auc_first_2000_after": _core.auc(scores[half:half + 2_000], y[half:half + 2_000].astype(np.uint32)) if y[half:half + 2_000].any() else None,
                       **{f"{k}_after": v for k, v in measured(alerts, y, half).items()}})


def best(run, repeats=5):
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        run()
        times.append(time.perf_counter() - started)
    return min(times)


def cost():
    scores = np.random.default_rng(0).gamma(2.0, 0.1, size=1_000_000)
    stages = {
        "ConformalScoreCalibrator(1000)": lambda: ConformalScoreCalibrator(1000),
        "ConformalScoreCalibrator(10000)": lambda: ConformalScoreCalibrator(10_000),
        "RollingQuantileCalibrator(1000)": lambda: RollingQuantileCalibrator(1000),
        "GaussianTailCalibrator()": lambda: GaussianTailCalibrator(),
        "GaussianTailCalibrator(1000)": lambda: GaussianTailCalibrator(1000),
        "AnomalyLikelihood()": lambda: AnomalyLikelihood(),
        "SPOTProbabilityCalibrator()": lambda: SPOTProbabilityCalibrator(),
        "StaticThreshold(0.99)": lambda: StaticThreshold(0.99),
        "QuantileThreshold(0.995)": lambda: QuantileThreshold(0.995),
        "AdaptiveThreshold()": lambda: AdaptiveThreshold(),
        "DynamicThreshold()": lambda: DynamicThreshold(),
        "Hysteresis(0.99, 0.9)": lambda: Hysteresis(0.99, 0.9),
        "ConsecutiveAnomalies(3)": lambda: ConsecutiveAnomalies(3),
        "AlertCooldown(100)": lambda: AlertCooldown(100),
    }
    for name, build in stages.items():
        write({"part": "cost", "stage": name, "ns_per_score_batch": 1e9 * best(lambda: build().update_many(scores)) / len(scores),
               "ns_per_score_one_by_one": 1e9 * best(lambda: [u(x) for u in [build().update] for x in scores[:200_000].tolist()], 3) / 200_000})
    X, _ = incidents(0, n=20_000)
    schema = schema_of(X)
    instances = [Instance(schema, x) for x in X]
    forest = lambda: anomaly.RobustRandomCutForest(schema)  # noqa: E731
    full = lambda: forest() | ConformalScoreCalibrator(1000) | StaticThreshold(0.99) | ConsecutiveAnomalies(3) | AlertCooldown(100)  # noqa: E731

    def loop(model, call):
        method = getattr(model, call)
        for instance in instances:
            method(instance)

    write({"part": "cost", "pipeline": "RobustRandomCutForest alone, one by one", "us_per_instance": 1e6 * best(lambda: loop(forest(), "score_then_train"), 3) / len(X)})
    write({"part": "cost", "pipeline": "with calibrator, threshold and two rules, one by one", "us_per_instance": 1e6 * best(lambda: loop(full(), "update"), 3) / len(X)})
    write({"part": "cost", "pipeline": "RobustRandomCutForest alone, update_many", "us_per_instance": 1e6 * best(lambda: forest().native.score_then_learn(X), 3) / len(X)})
    write({"part": "cost", "pipeline": "with calibrator, threshold and two rules, update_many", "us_per_instance": 1e6 * best(lambda: full().update_many(X), 3) / len(X)})
    model = full()
    model.update_many(X)
    import pickle
    blob = pickle.dumps(model)
    write({"part": "cost", "pipeline": "pickle of the pipeline", "bytes": len(blob), "stages_bytes": sum(len(pickle.dumps(s)) for s in model.stages),
           "save_ms": 1e3 * best(lambda: pickle.dumps(model)), "load_ms": 1e3 * best(lambda: pickle.loads(blob))})


def overhead():
    """The same pipeline measurements as in `cost`, with a detector fast enough for the stages to show."""
    X, _ = incidents(0, n=100_000)
    schema = schema_of(X)
    instances = [Instance(schema, x) for x in X]
    trees = lambda: anomaly.HalfSpaceTrees(schema)  # noqa: E731
    full = lambda: trees() | ConformalScoreCalibrator(1000) | StaticThreshold(0.99) | ConsecutiveAnomalies(3) | AlertCooldown(100)  # noqa: E731

    def loop(model, call):
        method = getattr(model, call)
        for instance in instances:
            method(instance)

    for name, run in (("HalfSpaceTrees alone, one by one", lambda: loop(trees(), "score_then_train")),
                      ("with calibrator, threshold and two rules, one by one", lambda: loop(full(), "update")),
                      ("HalfSpaceTrees alone, update_many", lambda: trees().native.score_then_learn(X)),
                      ("with calibrator, threshold and two rules, update_many", lambda: full().update_many(X))):
        write({"part": "overhead", "pipeline": name, "us_per_instance": 1e6 * best(run) / len(X)})


def spot():
    for q, init in ((1e-4, 1000), (1e-4, 10_000), (1e-3, 1000), (1e-3, 10_000)):
        for seed in range(10):
            x = np.random.default_rng(seed).exponential(size=200_000 + init)
            stage = SPOTProbabilityCalibrator(q=q, num_init=init)
            p = stage.update_many(x)
            write({"part": "spot", "q": q, "num_init": init, "seed": seed, "rate_over_q": float((p[init:] > 1 - q).mean() / q), "threshold": stage.threshold,
                   "true_quantile": float(-np.log(q))})


if __name__ == "__main__":
    {"scales": scales, "rules": rules, "drift": drift, "cost": cost, "overhead": overhead, "spot": spot}[sys.argv[1]]()
