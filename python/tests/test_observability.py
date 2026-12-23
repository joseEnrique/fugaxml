"""`DelayedLabels(on_metric=...)`: what a monitoring system is told, and that no key leaks into it."""
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import pytest

from fugaxml.classifier import AdaptiveRandomForestClassifier, NaiveBayes
from fugaxml.core import Instance
from fugaxml.evaluation import DelayedLabels
from fugaxml.foundation import FoundationAutoML
from fugaxml.stream import Schema

SCHEMA = Schema(["a", "b", "c", "d"], ["ok", "fail"])


class Fixed:
    def __init__(self, answer):
        self.answer = answer

    def predict(self, instance):
        return self.answer

    def train(self, instance):
        pass


def stream(n=1200):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    y[n // 2:] = 1 - y[n // 2:]  # the concept changes half way
    return X, y


def drive(session, X, y, start=0, stop=None):
    """Readings in order; labels 20 later, one in ten never, one in fifty twice, some for keys never predicted."""
    for i in range(start, stop or len(X)):
        session.predict(f"reading-{i}", Instance.from_array(SCHEMA, X[i]), timestamp=float(i))
        if i % 50 == 0:
            session.predict(f"reading-{i}", Instance.from_array(SCHEMA, X[i]), timestamp=float(i))  # delivered twice
        j = i - 20
        if j >= 0 and j % 10:
            session.label(f"reading-{j}", int(y[j]), timestamp=float(i))
            if j % 50 == 1:
                session.label(f"reading-{j}", int(y[j]), timestamp=float(i))
        if i % 97 == 0:
            session.label(f"never-{i}", 0, timestamp=float(i))


def test_every_event_is_reported_once_and_without_keys():
    X, y = stream()
    events, calls = defaultdict(list), []

    def on_metric(name, value):
        calls.append((name, value))
        events[name].append(value)

    learner = AdaptiveRandomForestClassifier(SCHEMA, ensemble_size=5, random_seed=1)
    session = DelayedLabels(learner, SCHEMA, max_pending=40, deduplicate=100, on_metric=on_metric)
    drive(session, X, y)

    assert all(isinstance(name, str) and isinstance(value, (int, float)) for name, value in calls), "names and numbers only: no key"
    assert sum(events["predictions"]) == 1200 and len(events["predict_seconds"]) == 1200
    for counter, name in (("labelled", "labelled"), ("expired", "expired"), ("unknown", "unknown_labels"),
                          ("duplicates", "duplicates"), ("duplicate_labels", "duplicate_labels")):
        assert sum(events[name]) == getattr(session, counter) > 0, name
    assert len(events["train_seconds"]) == session.labelled and min(events["train_seconds"] + events["predict_seconds"]) > 0
    assert events["label_delay"] == [20.0] * session.labelled
    assert sum(events["drifts"]) == learner.native.n_drifts > 0, "the forest's drift detections"
    assert "model_changes" not in events and "train_errors" not in events

    gauges = session.gauges()
    assert gauges["pending"] == session.pending > 30 and gauges["pending_bytes"] == session.pending * 4 * 8
    assert gauges["label_coverage"] == session.labelled / 1200 and gauges["mean_delay_seconds"] == 20.0
    assert gauges["model_bytes"] == learner.native.model_bytes > 0


def test_model_changes_and_training_errors_are_reported():
    X, y = stream(600)
    events = defaultdict(list)
    learner = FoundationAutoML(SCHEMA, {"ok": lambda: Fixed(0), "fail": lambda: Fixed(1), "bayes": lambda: NaiveBayes(SCHEMA)},
                               grace_period=40, warm_start=10, cycles=None)
    session = DelayedLabels(learner, SCHEMA, on_metric=lambda name, value: events[name].append(value))
    for i in range(600):
        session.predict(i, Instance.from_array(SCHEMA, X[i]))
        session.label(i, int(y[i]))
    assert sum(events["model_changes"]) == learner.telemetry["switches"] > 0
    assert "label_delay" not in events, "no timestamps, no delay"

    class Broken(Fixed):
        def train(self, instance):
            raise RuntimeError("no")

    events.clear()
    session = DelayedLabels(Broken(0), SCHEMA, on_metric=lambda name, value: events[name].append(value))
    session.predict("k", Instance.from_array(SCHEMA, X[0]))
    with pytest.raises(RuntimeError):
        session.label("k", 1)
    assert events["train_errors"] == [1] and events["labelled"] == [1] and "train_seconds" not in events


def test_the_callback_is_not_saved_and_a_restored_session_reports_only_what_is_new(tmp_path):
    X, y = stream()
    first, second = defaultdict(list), defaultdict(list)
    session = DelayedLabels(NaiveBayes(SCHEMA), SCHEMA, max_pending=40, deduplicate=100, on_metric=lambda name, value: first[name].append(value))
    drive(session, X, y, stop=700)
    session.save_checkpoint(tmp_path / "state")
    assert len(first["checkpoint_seconds"]) == 1 and first["checkpoint_bytes"][0] > 1000
    assert pickle.loads(pickle.dumps(session)).on_metric is None, "a lambda could not be pickled; the session still can"

    silent = DelayedLabels.from_checkpoint(tmp_path / "state")
    assert silent.on_metric is None
    resumed = DelayedLabels.from_checkpoint(tmp_path / "state", on_metric=lambda name, value: second[name].append(value))
    assert len(second["restore_seconds"]) == 1 and set(second) == {"restore_seconds"}
    drive(resumed, X, y, start=700)
    assert sum(first["predictions"]) + sum(second["predictions"]) == 1200
    assert sum(first["labelled"]) + sum(second["labelled"]) == resumed.labelled
    assert sum(first["expired"]) + sum(second["expired"]) == resumed.expired

    whole = DelayedLabels(NaiveBayes(SCHEMA), SCHEMA, max_pending=40, deduplicate=100)
    drive(whole, X, y)
    assert whole.evaluator.metrics() == resumed.evaluator.metrics(), "watching changes nothing"


def test_the_prometheus_example():
    pytest.importorskip("prometheus_client")
    from prometheus_client import generate_latest

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
    try:
        import prometheus_metrics as example
    finally:
        sys.path.pop(0)
    session, registry = example.run(1500)
    text = generate_latest(registry).decode()
    values = {line.split(" ")[0]: float(line.split(" ")[1]) for line in text.split("\n") if line and not line.startswith("#")}
    assert values['fugaxml_predictions_total{partition="0"}'] == 1500
    assert values['fugaxml_labelled_total{partition="0"}'] == session.labelled
    assert values['fugaxml_expired_total{partition="0"}'] == session.expired
    assert values['fugaxml_pending{partition="0"}'] == session.pending
    assert values['fugaxml_predict_seconds_count{partition="0"}'] == 1500
    assert values['fugaxml_label_delay_seconds_sum{partition="0"}'] == 20.0 * session.labelled
    labels = {part for line in values for part in line.partition("{")[2].rstrip("}").split(",") if part and not part.startswith("le=")}
    assert labels == {'partition="0"'}, "the only label is the one fixed for the session"


def test_a_callback_that_raises_changes_nothing_in_the_session(tmp_path):
    X, y = stream(600)

    def broken(name, value):
        raise RuntimeError("the monitoring system is down")

    plain = DelayedLabels(NaiveBayes(SCHEMA), SCHEMA, max_pending=100, deduplicate=50)
    watched = DelayedLabels(NaiveBayes(SCHEMA), SCHEMA, max_pending=100, deduplicate=50, on_metric=broken)
    drive(plain, X, y)
    with pytest.warns(RuntimeWarning, match="the monitoring system is down") as warned:
        drive(watched, X, y)
        watched.save_checkpoint(tmp_path / "session")
        restored = DelayedLabels.from_checkpoint(tmp_path / "session", on_metric=broken)
    assert len(warned) == 2, "one warning for each session, not one for each error"
    assert watched.metric_errors > 600 and plain.metric_errors == 0 and restored.metric_errors == 1
    for name in ("labelled", "expired", "unknown", "duplicates", "duplicate_labels", "pending", "train_errors"):
        assert getattr(watched, name) == getattr(plain, name) == getattr(restored, name), name
    assert watched.evaluator.accuracy() == plain.evaluator.accuracy()
    probe = Instance.from_array(SCHEMA, X[0])
    assert np.array_equal(watched.learner.predict_proba(probe), plain.learner.predict_proba(probe))
