"""Measurements of the 2026-12-22 probabilistic-metrics report.

    python docs/reports/metrics/bench_metrics.py            # everything, JSON on standard output
    JAVA_HOME=.tools/jdk python ... intervals               # one section; CapyMOA's intervals are added when it can be imported

Sections: evaluator, auc, intervals, multilabel. Seeds are fixed; times are the best of five.
"""
import json
import sys
import time

import numpy as np

from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.core import Instance, LabeledInstance, MultiLabelInstance, RegressionInstance
from fugaxml.evaluation import (ClassificationEvaluator, ClassificationWindowedEvaluator, DelayedLabels, MultiLabelEvaluator,
                                ProbabilisticEvaluator, ProbabilisticWindowedEvaluator)
from fugaxml.foundation.automl import FoundationAutoML
from fugaxml.multilabel import BinaryRelevance, OnlineThresholds
from fugaxml.regressor import AdaptiveInterval, AdaptiveRandomForestRegressor, FIMTDD
from fugaxml.stream import MultiLabelSchema, NumpyStream, Schema


def best(f, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return min(times)


def evaluator():
    """Cost per update, cost of reading the metrics, and the error of the fixed-memory areas against scikit-learn."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(0)
    n = 1_000_000
    y = (rng.random(n) < 0.05).astype(int)
    p = np.clip(0.05 + 0.3 * y + rng.normal(0, 0.15, n), 0, 1)
    ys, ps = y.tolist(), p.tolist()
    out = {}
    for name, make in (("cumulative, 1,000 bins", lambda: ProbabilisticEvaluator()),
                       ("window of 1,000", lambda: ProbabilisticWindowedEvaluator(window_size=1000)),
                       ("window of 100,000", lambda: ProbabilisticWindowedEvaluator(window_size=100_000))):
        def fill():
            e = make()
            e.window_size = None  # no rows: the cost of update alone
            for label, proba in zip(ys, ps):
                e.update(label, proba)
            return e
        seconds = best(fill, 3)
        e = fill()
        out[name] = {"microseconds per update": round(1e6 * seconds / n, 3), "milliseconds per metrics()": round(1e3 * best(e.metrics), 3)}
    e = ProbabilisticEvaluator()
    for label, proba in zip(ys, ps):
        e.update(label, proba)
    out["error against scikit-learn, 1,000,000 instances, 5 % positive"] = {
        "roc_auc": abs(e.roc_auc() - roc_auc_score(y, p)), "pr_auc": abs(e.pr_auc() - average_precision_score(y, p)),
        "scikit-learn roc_auc": roc_auc_score(y, p), "scikit-learn pr_auc": average_precision_score(y, p)}
    return out


def auc():
    """A Hoeffding tree on a stream with 5 % positives whose concept changes at 50,000: AUC of the probabilities and of the classes."""
    rng = np.random.default_rng(1)
    n, change = 100_000, 50_000
    X = rng.normal(size=(n, 6))
    score = np.where(np.arange(n) < change, X[:, 0] + 0.5 * X[:, 1], X[:, 2] - 0.5 * X[:, 3]) + rng.normal(0, 0.7, n)
    y = (score > np.quantile(score, 0.95)).astype(int)
    stream = NumpyStream(X, y)
    schema = stream.get_schema()
    learner = HoeffdingTree(schema)
    soft, hard = ProbabilisticEvaluator(), ClassificationEvaluator(schema=schema)
    soft_w, hard_w = ProbabilisticWindowedEvaluator(window_size=5000), ClassificationWindowedEvaluator(schema=schema, window_size=5000)
    rows = {}
    for i in range(n):
        instance = LabeledInstance(schema, X[i], int(y[i]))
        proba, prediction = learner.predict_proba(instance), learner.predict(instance)
        for e in (soft, soft_w):
            e.update(y[i], proba)
        for e in (hard, hard_w):
            e.update(int(y[i]), prediction)
        learner.train(instance)
        if (i + 1) in (45_000, 50_000, 55_000, 60_000, 100_000):
            window = dict(zip(hard_w.metrics_header(), hard_w.metrics()))
            rows[i + 1] = {"cumulative roc_auc of probabilities": round(soft.roc_auc(), 4), "cumulative roc_auc of classes": round(hard.roc_auc(), 4),
                           "window roc_auc of probabilities": round(soft_w.roc_auc(), 4), "window roc_auc of classes": round(window["roc_auc"], 4),
                           "cumulative pr_auc": round(soft.pr_auc(), 4), "window pr_auc": round(soft_w.pr_auc(), 4),
                           "cumulative brier": round(soft.brier(), 4), "window brier": round(soft_w.brier(), 4),
                           "cumulative ece": round(soft.ece(), 4), "window ece": round(soft_w.ece(), 4),
                           "cumulative accuracy": round(hard.accuracy(), 2)}
    return rows


def friedman(n, seed, change):
    """Friedman's function; after `change` the inputs swap roles and the noise triples."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, 10))
    before = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    after = 10 * np.sin(np.pi * X[:, 3] * X[:, 4]) + 20 * (X[:, 1] - 0.5) ** 2 + 10 * X[:, 0] + 5 * X[:, 2]
    late = np.arange(n) >= change
    return X, np.where(late, after, before) + rng.normal(0, np.where(late, 3.0, 1.0))


def intervals():
    """Coverage and width of 90 % intervals by label delay (the horizon), before and after a change at 10,000."""
    n, change = 20_000, 10_000
    X, y = friedman(n, 2, change)
    schema = NumpyStream(X[:2], y[:2], target_type="numeric").get_schema()
    spans = {"before the change (2,000 to 10,000)": (2000, change), "first 1,000 after": (change, change + 1000),
             "rest (11,000 to 20,000)": (change + 1000, n)}
    out = {}
    for name, make in (("FIMTDD", lambda: FIMTDD(schema)), ("AdaptiveRandomForestRegressor of 10", lambda: AdaptiveRandomForestRegressor(schema, ensemble_size=10))):
        for gamma in (0.0, 0.005):
            for delay in (0, 10, 100):
                model = AdaptiveInterval(make(), coverage=0.9, window=500, gamma=gamma)
                session = DelayedLabels(model, schema, max_pending=delay + 10)
                hit, width = np.zeros(n, bool), np.full(n, np.nan)
                start = time.perf_counter()
                for i in range(n):
                    prediction = session.predict(i, Instance.from_array(schema, X[i]))
                    half = model.half_width
                    hit[i], width[i] = abs(y[i] - (prediction or 0.0)) <= half, 2 * half
                    if i >= delay:
                        session.label(i - delay, float(y[i - delay]))
                seconds = time.perf_counter() - start
                row = {"seconds": round(seconds, 2)}
                for span, (a, b) in spans.items():
                    finite = np.isfinite(width[a:b])
                    row[span] = {"coverage": round(float(hit[a:b].mean()), 3), "mean width": round(float(width[a:b][finite].mean()), 2)}
                out[f"{name}, gamma={gamma}, labels {delay} later"] = row
    try:  # the same stream through CapyMOA's intervals, labels at once
        from capymoa.uncertainty import MVE, AdaPI
        from capymoa.regressor import FIMTDD as CapyFIMTDD
        from capymoa.stream import NumpyStream as CapyStream

        cschema = CapyStream(X, y, target_type="numeric").get_schema()
        for name, make in (("CapyMOA MVE(FIMTDD)", lambda: MVE(cschema, base_learner=CapyFIMTDD(cschema), confidence_level=0.9)),
                           ("CapyMOA AdaPI(FIMTDD)", lambda: AdaPI(cschema, base_learner=CapyFIMTDD(cschema), confidence_level=0.9))):
            model, cstream = make(), CapyStream(X, y, target_type="numeric")
            hit, width = np.zeros(n, bool), np.full(n, np.nan)
            for i in range(n):
                instance = cstream.next_instance()
                interval = model.predict(instance)
                if interval is not None:
                    hit[i], width[i] = interval[0] <= y[i] <= interval[2], interval[2] - interval[0]
                model.train(instance)
            out[name + ", labels at once"] = {span: {"coverage": round(float(hit[a:b].mean()), 3), "mean width": round(float(np.nanmean(width[a:b])), 2)}
                                              for span, (a, b) in spans.items()}
    except Exception as error:
        out["CapyMOA"] = f"not run: {type(error).__name__}: {error}"
    return out


FAILURES = MultiLabelSchema([f"s{i}" for i in range(6)], ["bearing", "overheat", "leak"])


def failures(n, seed):
    """Three failure types of different rarity (about 20 %, 5 % and 1 %), each from its own sensors."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    noise = rng.normal(0, 0.4, size=(n, 3))
    Y = np.stack([X[:, 0] + X[:, 1] + noise[:, 0] > 1.25, X[:, 2] - X[:, 3] + noise[:, 1] > 2.4, X[:, 4] * 1.2 + X[:, 5] + noise[:, 2] > 3.7], axis=1)
    return X, Y.astype(np.int64)


def multilabel():
    n = 30_000
    X, Y = failures(n, 3)
    out = {"positives per label, %": [round(100 * float(v), 2) for v in Y.mean(axis=0)]}

    # 1. what each selection metric picks, and what the pick is worth over the rest of the stream
    def candidates():
        return {"thresholds at 0.5": lambda: BinaryRelevance(FAILURES, lambda s: HoeffdingTree(s, grace_period=50)),
                "learned thresholds": lambda: OnlineThresholds(BinaryRelevance(FAILURES, lambda s: HoeffdingTree(s, grace_period=50)))}

    def miss_costs_20(y_true, y_pred):
        known = y_true >= 0
        return float((20.0 * ((y_true == 1) & (y_pred == 0)) + ((y_true == 0) & (y_pred == 1)))[known].sum())

    for name, metric in (("hamming", None), ("macro_f1", "macro_f1"), ("cost: a miss is 20 false alarms", miss_costs_20)):
        automl = FoundationAutoML(FAILURES, candidates(), grace_period=5000, warm_start=2000, metric=metric)
        evaluator, cost = MultiLabelEvaluator(schema=FAILURES), 0.0
        for i in range(n):
            instance = MultiLabelInstance(FAILURES, X[i], Y[i])
            prediction = automl.predict(instance)
            if i >= 7000:  # after the comparison has ended
                evaluator.update(Y[i], prediction)
                cost += miss_costs_20(Y[i], np.zeros(3, np.int64) if prediction is None else np.asarray(prediction))
            automl.train(instance)
        out[f"selection by {name}"] = {"chosen": automl.incumbent, "scores": {h["candidate"]: round(h["score"], 4) for h in automl.history},
                                       "macro_f1 after": round(evaluator.macro_f1(), 2), "hamming_loss after": round(evaluator.hamming_loss(), 3),
                                       "cost per 1,000 after": round(1000 * cost / (n - 7000), 1)}

    # 2. each failure type confirmed after its own delay, against waiting for the slowest
    delays = (20, 500, 5000)

    def run(partial):
        session = DelayedLabels(BinaryRelevance(FAILURES, lambda s: HoeffdingTree(s, grace_period=50)), FAILURES, max_pending=6000)
        fresh = MultiLabelEvaluator(schema=FAILURES)  # the predictions themselves, against the truth
        start = time.perf_counter()
        for i in range(n):
            prediction = session.predict(i, Instance.from_array(FAILURES, X[i]))
            if i >= 10_000:
                fresh.update(Y[i], prediction)
            if partial:
                for label, delay in enumerate(delays):
                    if i >= delay:
                        part = np.full(3, -1)
                        part[label] = Y[i - delay, label]
                        session.label(i - delay, part)
            elif i >= max(delays):
                session.label(i - max(delays), Y[i - max(delays)])
        return {"macro_f1 of the predictions from 10,000 on": round(fresh.macro_f1(), 2), "per-label F1": [round(float(v), 1) for v in fresh.per_label_f1()],
                "completely labelled": session.labelled, "partial deliveries": session.partial_labels, "waiting at the end": session.pending,
                "seconds": round(time.perf_counter() - start, 2)}

    out[f"labels after {delays} events, each when it is known"] = run(True)
    out[f"labels all together after {max(delays)} events"] = run(False)
    return out


if __name__ == "__main__":
    sections = {"evaluator": evaluator, "auc": auc, "intervals": intervals, "multilabel": multilabel}
    chosen = sys.argv[1:] or list(sections)
    print(json.dumps({name: sections[name]() for name in chosen}, indent=1))
