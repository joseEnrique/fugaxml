"""Twenty machines, rare failures, a known drift, late and missing labels, duplicates and one restart.

    python docs/reports/final/experiment.py                 # the full run (60 days), writes results.json next to this file
    python docs/reports/final/experiment.py --days 6 --machines 5

Every machine sends a reading of four sensors every 10 minutes. A failure is preceded by 12 hours of
degradation; the question asked of each reading is "will this machine fail within the next 6 hours?".
Half way, every temperature sensor is recalibrated (+6) and failures stop showing in the temperature and
show in the vibration instead: the drift, whose time is known.

The answer to a reading is known 6 hours later and reported up to 6 hours after that; 15 % of the answers
never arrive; 3 % of the readings and of the answers are delivered twice. At 70 % of the stream the
session is saved, dropped and restored.

The learner is a `Pipeline` (features from the earlier readings of the same machine, then the model)
inside a `DelayedLabels` session. Quality is computed against the truth of the simulation for every
reading, also those whose label never arrived.
"""
import argparse
import heapq
import json
import os
import pickle
import shutil
import sys
import tempfile
import time

import numpy as np

from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree
from fugaxml.core import Instance
from fugaxml.evaluation import DelayedLabels, ProbabilisticEvaluator
from fugaxml.preprocessing import EntityFeatures, Pipeline
from fugaxml.stream import Schema

STEP = 1 / 6                      # hours between readings of a machine
HORIZON, DEGRADATION = 6.0, 12.0  # hours
FEATURES = ["machine", "hour", "temperature", "vibration", "pressure", "load"]
SENSORS = FEATURES[2:]


def simulate(machines: int, days: int, seed: int):
    """`(X, truth, failures)`: readings in time order, whether each machine fails within 6 hours of its
    reading, and the `(machine, hour)` of every failure."""
    rng = np.random.default_rng(seed)
    steps = int(days * 24 / STEP)
    drift = days * 24 / 2
    base = rng.normal([70.0, 1.0, 5.0, 0.6], [4.0, 0.1, 0.3, 0.1], size=(machines, 4))
    rows, truth, failures = [], [], []
    for m in range(machines):
        hours = (np.arange(steps) + rng.random()) * STEP          # machines are not in phase
        fails, t = [], rng.exponential(8 * 24)                    # a failure every 8 days on average, then a day of repair
        while t < days * 24:
            fails.append(t)
            t += 24 + rng.exponential(8 * 24)
        x = base[m] + rng.normal(0, [1.0, 0.05, 0.1, 0.05], size=(steps, 4))
        x[:, 0] += 3 * np.sin(2 * np.pi * hours / 24)             # day and night
        x[hours >= drift, 0] += 6.0                               # the recalibration
        y = np.zeros(steps, dtype=np.int64)
        for f in fails:
            wear = np.clip((hours - (f - DEGRADATION)) / DEGRADATION, 0, 1) * (hours < f)
            if f < drift:
                x[:, 0] += 8 * wear                               # before the drift a failure heats the machine
            else:
                x[:, 1] += 0.4 * wear * (1 + rng.normal(0, 0.3, steps))  # afterwards it makes it shake
            y[(hours < f) & (hours >= f - HORIZON)] = 1
            failures.append((m, f))
        rows.append(np.column_stack([np.full(steps, m), hours, x]))
        truth.append(y)
    X, truth = np.concatenate(rows), np.concatenate(truth)
    order = np.argsort(X[:, 1], kind="stable")
    return X[order], truth[order], failures


class Scored:
    """A classifier that remembers the probability of failure it gave last, for the PR-AUC."""

    def __init__(self, inner):
        self.inner, self.last = inner, 0.0

    def __getattr__(self, name):  # the drift count and the size of the model
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def predict(self, instance):
        proba = self.inner.predict_proba(instance)
        self.last = 0.0 if proba is None or len(proba) < 2 else float(proba[1])
        return None if proba is None else int(np.argmax(proba))

    def train(self, instance):
        self.inner.train(instance)


MODELS = {
    "arf": lambda s: Scored(AdaptiveRandomForestClassifier(s, ensemble_size=30, random_seed=1)),
    "tree": lambda s: Scored(HoeffdingTree(s)),
}


def build(model: str, machines: int, on_metric=None):
    schema = Schema(FEATURES, ["ok", "fails"])
    features = lambda s: EntityFeatures(s, values=SENSORS, entity="machine", time="hour", differences=[1, 6],  # noqa: E731
                                        windows=[6, 36], ewma=[0.05])
    learner = Pipeline(schema, features, MODELS[model])
    session = DelayedLabels(learner, schema, max_pending=machines * 144 * 2, max_delay=24.0, deduplicate=machines * 200,
                            on_metric=on_metric)
    return session, schema


def rss_bytes() -> int:
    """Resident memory of this process; 0 where the system has no /proc (the report was made on Linux)."""
    try:
        with open("/proc/self/status") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmRSS"))
    except FileNotFoundError:
        return 0


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def run(model: str = "arf", machines: int = 20, days: int = 60, seed: int = 0, restart: bool = True) -> dict:
    X, truth, failures = simulate(machines, days, seed)
    n, drift = len(X), days * 24 / 2
    rng = np.random.default_rng(seed + 1)
    arrives = np.where(rng.random(n) < 0.15, np.inf, X[:, 1] + HORIZON + rng.random(n) * 6)   # when each label is reported
    twice_reading, twice_label = rng.random(n) < 0.03, rng.random(n) < 0.03

    times = {"predict_seconds": [], "train_seconds": []}
    counts = {}

    def on_metric(name, value):
        if name in times:
            times[name].append(value)
        else:
            counts[name] = counts.get(name, 0) + value

    session, schema = build(model, machines, on_metric)
    predicted, proba = np.zeros(n, dtype=np.int64), np.zeros(n)
    labels, restore = [], {}                                                                   # labels on their way: (hour, reading)
    start = time.perf_counter()
    for i in range(n):
        now = X[i, 1]
        while labels and labels[0][0] <= now:                                                  # the labels reported before this reading
            at, j = heapq.heappop(labels)
            session.label(j, int(truth[j]), timestamp=at)
        if restart and i == int(0.7 * n):
            folder = tempfile.mkdtemp()
            try:
                t = time.perf_counter()
                session.save_checkpoint(folder, position=i)
                restore["save_seconds"] = time.perf_counter() - t
                restore["checkpoint_bytes"] = sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(folder) for name in names)
                restore["pending_at_restart"] = session.pending
                del session
                t = time.perf_counter()
                session = DelayedLabels.from_checkpoint(folder, on_metric=on_metric)
                restore["restore_seconds"] = time.perf_counter() - t
                assert session.position == i
            finally:
                shutil.rmtree(folder)
        instance = Instance.from_array(schema, X[i])
        answer = session.predict(i, instance, timestamp=now)
        predicted[i], proba[i] = 0 if answer is None else answer, session.learner.learner.last
        if twice_reading[i]:
            assert session.predict(i, instance, timestamp=now) == answer                       # the same answer; nothing is asked again
        if np.isfinite(arrives[i]):
            heapq.heappush(labels, (arrives[i], i))
            if twice_label[i]:
                heapq.heappush(labels, (arrives[i] + 1.0, i))
    seconds = time.perf_counter() - start

    # Quality against the truth of every reading, the first day apart (nothing is known yet).
    scored = X[:, 1] >= 24
    hour, machine = X[:, 1], X[:, 0].astype(int)

    def quality(mask):
        y, p = truth[mask], predicted[mask]
        tp, fp, fn, tn = ((y == 1) & (p == 1)).sum(), ((y == 0) & (p == 1)).sum(), ((y == 1) & (p == 0)).sum(), ((y == 0) & (p == 0)).sum()
        ranking = ProbabilisticEvaluator()
        for a, b in zip(y.tolist(), proba[mask].tolist()):
            ranking.update(a, b)
        return {"readings": int(mask.sum()), "positives": int(y.sum()), "macro_f1": float((f1(tp, fp, fn) + f1(tn, fn, fp)) / 2),
                "f1_fails": float(f1(tp, fp, fn)), "pr_auc": ranking.metrics_dict()["pr_auc"] if y.sum() else None}

    # Alerts: a false alarm is a run of consecutive alerts of a machine with no failure within 12 hours after it starts.
    false_alarms, leads, caught = 0, [], 0
    by_machine = {m: sorted(f for mm, f in failures if mm == m) for m in range(machines)}
    for m in range(machines):
        mine = np.flatnonzero((machine == m) & scored)
        alert = predicted[mine] == 1
        starts = mine[alert & ~np.concatenate([[False], alert[:-1]])]
        for s in starts:
            if not any(0 < f - hour[s] <= DEGRADATION for f in by_machine[m]):
                false_alarms += 1
        for f in by_machine[m]:
            if f < 24:
                continue
            before = mine[(hour[mine] < f) & (hour[mine] >= f - DEGRADATION) & alert]
            if len(before):
                caught += 1
                leads.append(float(f - hour[before[0]]))
    n_failures = sum(1 for _, f in failures if f >= 24)

    # Recovery: PR-AUC of every 3 days, against that of the 9 days before the drift.
    pieces = []
    for lo in np.arange(24, days * 24, 72):
        mask = (hour >= lo) & (hour < lo + 72)
        if truth[mask].sum():
            pieces.append((float(lo), quality(mask)["pr_auc"]))
    reference = np.mean([v for lo, v in pieces if drift - 216 <= lo < drift]) if any(drift - 216 <= lo < drift for lo, _ in pieces) else None
    recovered = next((lo + 72 - drift for lo, v in pieces if lo >= drift and reference and v >= 0.9 * reference), None)

    pipeline = session.learner
    gauges = session.gauges()
    predict = np.array(times["predict_seconds"])
    return {
        "model": model, "machines": machines, "days": days, "seed": seed, "readings": n, "failures": n_failures, "restart": restart,
        "all": quality(scored), "before_drift": quality(scored & (hour < drift)), "after_drift": quality(scored & (hour >= drift)),
        "false_alarms_per_machine_day": false_alarms / (machines * (days - 1)),
        "failures_alerted": caught, "median_lead_hours": float(np.median(leads)) if leads else None,
        "pr_auc_by_3_days": pieces, "pr_auc_before_drift": reference, "hours_to_recover": recovered,
        "session": {"labelled": session.labelled, "expired": session.expired, "duplicates": session.duplicates,
                    "duplicate_labels": session.duplicate_labels, "unknown": session.unknown, "pending": session.pending,
                    "label_coverage": gauges["label_coverage"], "mean_delay_hours": gauges["mean_delay_seconds"]},
        "reported": {k: int(v) for k, v in counts.items() if k in ("predictions", "labelled", "expired", "duplicates", "duplicate_labels", "drifts")},
        "seconds": seconds, "readings_per_second": n / seconds,
        "predict_p50_us": float(np.percentile(predict, 50) * 1e6), "predict_p99_us": float(np.percentile(predict, 99) * 1e6),
        "seconds_predicting": float(predict.sum()), "seconds_training": float(np.sum(times["train_seconds"])),
        "rss_bytes": rss_bytes(),
        "bytes": {"model": int(pipeline.learner.native.model_bytes), "pending": int(gauges["pending_bytes"]),
                  "history": len(pickle.dumps(pipeline.transforms))},
        **restore,
        "predictions_checksum": int(np.dot(predicted, np.arange(n) % 9973)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--machines", type=int, default=20)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--seeds", type=int, default=3)
    arguments = parser.parse_args()
    results = []
    for model in MODELS:
        for seed in range(arguments.seeds):
            result = run(model, arguments.machines, arguments.days, seed)
            if seed == 0:  # the restart changes nothing: the run without it gives the same predictions
                same = run(model, arguments.machines, arguments.days, seed, restart=False)["predictions_checksum"] == result["predictions_checksum"]
                result["same_as_without_restart"] = same
            results.append(result)
            print(model, seed, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items()
                                if k in ("readings", "failures", "false_alarms_per_machine_day", "failures_alerted", "median_lead_hours",
                                         "hours_to_recover", "readings_per_second", "predict_p99_us", "restore_seconds", "same_as_without_restart")},
                  {k: round(v, 3) for k, v in result["all"].items() if isinstance(v, float)}, flush=True)
    full = arguments.machines == 20 and arguments.days == 60
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json" if full else "results-small.json")
    with open(path, "w") as out:
        json.dump(results, out, indent=1)
