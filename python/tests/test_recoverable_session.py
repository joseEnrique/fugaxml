"""A session that is stopped and restored continues as if it had never stopped;
messages delivered twice and labels that come first are handled as documented."""
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

from fugaxml import _checkpoint
from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree, NaiveBayes
from fugaxml.core import Instance
from fugaxml.evaluation import (ClassificationEvaluator, ClassificationWindowedEvaluator, DelayedLabels, prequential_evaluation)
from fugaxml.foundation import FoundationAutoML
from fugaxml.multilabel import BinaryRelevance, OnlineThresholds
from fugaxml.preprocessing import EntityFeatures, Imputer, Pipeline, StandardScaler
from fugaxml.stream import CSVChunkStream, IterableStream, MultiLabelSchema, NumpyStream, Schema

FEATURES = ["machine", "t", "temperature", "pressure"]


# -- the scenario, importable by the process that resumes ---------------------------------------------
class Threshold:
    """A candidate for model selection: says `fail` above a temperature, and remembers how many it has learned."""

    def __init__(self, limit):
        self.limit, self.learned = limit, 0

    def predict(self, instance):
        return int(instance.x[2] > self.limit)

    def train(self, instance):
        self.learned += 1


CANDIDATES = {"low": lambda: Threshold(60.0), "middle": lambda: Threshold(70.0), "high": lambda: Threshold(80.0)}


def features(schema):
    return EntityFeatures(schema, values=["temperature"], entity="machine", time="t", lags=[1], differences=[1], windows=[4], elapsed=True)


def build(kind):
    """`(session, labels of each reading)` for one of the three scenarios."""
    rng = np.random.default_rng(3)
    n = 900
    X = np.column_stack([rng.integers(0, 4, n), np.cumsum(rng.random(n)), rng.normal(70, 6, n), rng.normal(3, 1, n)])
    X[rng.random(n) < 0.1, 3] = np.nan
    fails = (X[:, 2] + rng.normal(0, 2, n) > 72).astype(int)
    if kind == "forest":       # transforms with state per machine, an ensemble with random numbers and drift detectors
        schema = Schema(FEATURES, ["ok", "fail"])
        learner = Pipeline(schema, features, Imputer, StandardScaler, lambda s: AdaptiveRandomForestClassifier(s, ensemble_size=5, random_seed=7))
        labels = fails
    elif kind == "thresholds":  # multi-label, with thresholds learned from the probabilities given at the time
        schema = MultiLabelSchema(FEATURES, ["hot", "leak"])
        learner = Pipeline(schema, Imputer, lambda s: OnlineThresholds(BinaryRelevance(s, NaiveBayes), min_positives=2))
        labels = np.stack([fails, (X[:, 2] > 78).astype(int)], axis=1)
    else:                       # model selection: the incumbent changes while observations wait
        schema = Schema(FEATURES, ["ok", "fail"])
        learner = FoundationAutoML(schema, CANDIDATES, grace_period=40, warm_start=10, cycles=None)
        labels = fails
    session = DelayedLabels(learner, schema, max_pending=60, window_size=100, max_delay=45.0, deduplicate=200, hold_labels=20)
    return session, schema, X, labels


def events(n):
    """What arrives, in order: readings, their labels some time later (one in ten never), some of each twice, some labels first."""
    rng = np.random.default_rng(11)
    arrivals = []
    for i in range(n):
        arrivals.append((i + rng.random() * 0.5, "reading", i))
        if rng.random() < 0.08:
            arrivals.append((i + 1 + rng.random() * 5, "reading", i))                # delivered again
        if rng.random() < 0.9:
            at = i - 0.4 if rng.random() < 0.05 else i + 1 + rng.exponential(12.0)    # a few labels before their reading
            arrivals.append((at, "label", i))
            if rng.random() < 0.08:
                arrivals.append((at + rng.random() * 30, "label", i))                # delivered again
    return [(kind, i) for _, kind, i in sorted(arrivals)]


def run(session, schema, X, labels, sequence, log):
    for kind, i in sequence:
        if kind == "reading":
            prediction = session.predict(i, Instance.from_array(schema, X[i]), timestamp=float(X[i, 1]))
            log.setdefault(str(i), np.asarray(prediction).tolist())
        else:
            session.label(i, labels[i], timestamp=float(X[i, 1]) + 1.0)


def summary(session, log):
    learner = session.learner
    out = {"predictions": log, "metrics": session.evaluator.metrics(), "windows": [list(row) for row in session.evaluator.result_windows],
           "counters": [session.pending, session.held, session.labelled, session.expired, session.unknown, session.duplicates,
                        session.duplicate_labels, session.train_errors, session._clock, session.watermark, session.mean_delay]}
    if isinstance(learner, FoundationAutoML):
        out["selection"] = [learner.incumbent, learner.telemetry["switches"], learner.telemetry["instances"],
                            [(h["candidate"], h["outcome"], h["instances"], h["score"]) for h in learner.history]]
    elif isinstance(learner.learner, OnlineThresholds):
        out["thresholds"] = learner.learner.thresholds.tolist()
    else:
        out["entities"] = [learner.transforms[0].entities, learner.transforms[0].late_readings]
    return json.loads(json.dumps(out))  # as it comes back from the other process


def restore(kind, directory):
    if kind != "selection":
        return DelayedLabels.from_checkpoint(directory)
    return DelayedLabels.from_checkpoint(directory, learner=FoundationAutoML.from_checkpoint(os.path.join(directory, "learner.ckpt"), CANDIDATES))


def resume(kind, directory, out):
    """Run in another process: restores the session and finishes the stream."""
    _, schema, X, labels = build(kind)
    session = restore(kind, directory)
    with open(os.path.join(directory, "log.json")) as f:
        log = json.load(f)
    run(session, schema, X, labels, events(len(X))[session.position:], log)
    with open(out, "w") as f:
        json.dump(summary(session, log), f)


# -- C1: continuous against interrupted ------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["forest", "thresholds", "selection"])
def test_an_interrupted_session_continues_as_the_uninterrupted_one(kind, tmp_path):
    session, schema, X, labels = build(kind)
    sequence, log = events(len(X)), {}
    run(session, schema, X, labels, sequence, log)
    whole = summary(session, log)
    assert whole["counters"][2] > 600 and whole["counters"][3] > 0 and whole["counters"][5] > 20 and whole["counters"][6] > 20, whole["counters"]
    if kind == "selection":
        assert whole["selection"][1] >= 1, "the incumbent changed at least once"

    for stop in (137, 500):                                          # with observations waiting and labels held
        session, schema, X, labels = build(kind)
        log, directory = {}, str(tmp_path / f"at-{stop}")
        run(session, schema, X, labels, sequence[:stop], log)
        assert session.pending > 0
        session.save_checkpoint(directory, position=stop)
        before = summary(session, dict(log))
        assert summary(restore(kind, directory), dict(log)) == before, "restored in this process"
        with open(os.path.join(directory, "log.json"), "w") as f:
            json.dump(log, f)
        out = str(tmp_path / f"out-{stop}.json")
        code = f"import sys; sys.path.insert(0, {os.path.dirname(__file__)!r}); import test_recoverable_session as t; t.resume({kind!r}, {directory!r}, {out!r})"
        subprocess.run([sys.executable, "-c", code], check=True)
        with open(out) as f:
            assert json.load(f) == whole, f"stopped after {stop} events and finished in another process"


def test_pickle_is_enough_when_the_learner_can_be_pickled():
    session, schema, X, labels = build("forest")
    sequence, log = events(len(X)), {}
    run(session, schema, X, labels, sequence[:300], log)
    copy, copied = pickle.loads(pickle.dumps(session)), dict(log)
    run(session, schema, X, labels, sequence[300:], log)
    run(copy, schema, X, labels, sequence[300:], copied)
    assert summary(copy, copied) == summary(session, log)


def test_the_metrics_objects_survive_pickle():
    schema = Schema(["v"], ["a", "b", "c"])
    rng = np.random.default_rng(0)
    for evaluator in (ClassificationEvaluator(schema, 50), ClassificationWindowedEvaluator(schema, 50)):
        pairs = rng.integers(0, 3, size=(240, 2))
        for y, p in pairs[:170]:
            evaluator.update(int(y), int(p))
        copy = pickle.loads(pickle.dumps(evaluator))
        np.testing.assert_equal(copy.metrics(), evaluator.metrics())
        assert len(copy.result_windows) == len(evaluator.result_windows) == 3
        for y, p in pairs[170:]:
            evaluator.update(int(y), int(p))
            copy.update(int(y), int(p))
        np.testing.assert_equal(copy.metrics(), evaluator.metrics())     # NaN where a class was never predicted, in both
        np.testing.assert_equal(copy.result_windows, evaluator.result_windows)


def test_a_checkpoint_is_validated_and_replaced_in_one_step(tmp_path):
    schema = Schema(["v"], ["ok", "fail"])
    directory = str(tmp_path / "session")
    session = DelayedLabels(HoeffdingTree(schema), schema)
    session.predict("a", Instance.from_array(schema, [1.0]))
    session.save_checkpoint(directory, position={"partition 0": 17})
    assert sorted(os.listdir(directory)) == ["MANIFEST.json", "learner.ckpt", "session.pkl"] and os.listdir(tmp_path) == ["session"]
    restored = DelayedLabels.from_checkpoint(directory)
    assert restored.position == {"partition 0": 17} and restored.pending == 1 and restored.label("a", 1)

    class Unsavable(HoeffdingTree):
        def __reduce__(self):
            raise OSError("disk full")

    broken = DelayedLabels(Unsavable(schema), schema)
    with pytest.raises(ValueError, match="cannot be saved"):
        broken.save_checkpoint(directory)
    assert DelayedLabels.from_checkpoint(directory).pending == 1 and os.listdir(tmp_path) == ["session"], "the previous checkpoint is intact"

    state = pickle.load(open(os.path.join(directory, "session.pkl"), "rb"))
    os.remove(os.path.join(directory, "MANIFEST.json"))   # the files are edited below: without it they are read as before 0.9
    assert state["format"] == DelayedLabels.CHECKPOINT_FORMAT and state["kind"] == "DelayedLabels" and state["fugaxml"]
    pickle.dump({**state, "format": 99}, open(os.path.join(directory, "session.pkl"), "wb"))
    with pytest.raises(ValueError, match="format 99 .* is newer"):
        DelayedLabels.from_checkpoint(directory)
    pickle.dump({**state, "kind": "FoundationAutoML"}, open(os.path.join(directory, "session.pkl"), "wb"))
    with pytest.raises(ValueError, match="not a DelayedLabels checkpoint"):
        DelayedLabels.from_checkpoint(directory)
    with open(os.path.join(directory, "learner.ckpt"), "wb") as f:   # a learner file that is not a model of this library
        f.write(b"not a model")
    pickle.dump(state, open(os.path.join(directory, "session.pkl"), "wb"))
    with pytest.raises(Exception):
        DelayedLabels.from_checkpoint(directory)

    # stopped between the two renames: the previous checkpoint is still found
    session.save_checkpoint(directory, keep_previous=False)
    os.rename(directory, directory + ".old")
    assert DelayedLabels.from_checkpoint(directory).pending == 1
    with _checkpoint.replacing(directory) as folder:
        assert ".new-" in folder and os.path.exists(directory + ".old"), "the previous checkpoint stays until the new one is in place"


# -- C2: duplicates, labels that come first, the three times ---------------------------------------------
class Counting:
    def __init__(self):
        self.asked, self.trained = 0, []

    def predict(self, instance):
        self.asked += 1
        return self.asked % 2

    def train(self, instance):
        self.trained.append(instance.y_index)


def test_a_repeated_label_and_a_repeated_pair_are_different_things():
    schema = Schema(["v"], ["ok", "fail"])
    x = Instance.from_array(schema, [1.0])

    plain = DelayedLabels(Counting(), schema)                        # without deduplication
    plain.predict("a", x)
    assert plain.label("a", 1) and not plain.label("a", 1) and plain.unknown == 1, "a repeated label is ignored"
    plain.predict("a", x)                                            # the pair again: a new observation, scored again
    assert plain.label("a", 1) and plain.labelled == 2 and plain.learner.trained == [1, 1]
    with pytest.raises(ValueError, match="already waiting"):
        plain.predict("b", x)
        plain.predict("b", x)

    once = DelayedLabels(Counting(), schema, deduplicate=2)
    first = once.predict("a", x)
    assert once.predict("a", x) == first and once.learner.asked == 1 and once.duplicates == 1, "redelivered while waiting"
    assert once.label("a", 1) and not once.label("a", 1) and once.duplicate_labels == 1 and once.unknown == 0
    assert once.predict("a", x) == first and once.learner.asked == 1 and once.duplicates == 2, "the pair again: the first prediction"
    assert not once.label("a", 0) and once.labelled == 1 and once.learner.trained == [1] and once.duplicate_labels == 2
    for key in ("b", "c"):                                           # only the last two labelled keys are remembered
        once.predict(key, x)
        once.label(key, 0)
    assert len(once._done) == 2 and "a" not in once._done
    once.predict("a", x)
    assert once.learner.asked == 4 and once.pending == 1, "forgotten: it is a new observation"
    with pytest.raises(ValueError):
        DelayedLabels(Counting(), schema, deduplicate=-1)


def test_labels_that_come_before_their_observation():
    schema = Schema(["v"], ["ok", "fail"])
    x = Instance.from_array(schema, [1.0])
    session = DelayedLabels(Counting(), schema, hold_labels=2, deduplicate=10)
    assert not session.label("a", 1) and session.held == 1 and session.unknown == 0
    with pytest.raises(ValueError):
        session.label("b", 5)                                        # checked before it is held
    assert session.predict("a", x) == 1 and session.held == 0 and session.pending == 0
    assert session.labelled == 1 and session.learner.trained == [1] and session.evaluator.get_instances_seen() == 1
    for key in ("b", "c", "d"):
        session.label(key, 0)
    assert session.held == 2 and session.unknown == 1, "the oldest held label was dropped"
    session.predict("b", x)
    assert session.pending == 1 and session.labelled == 1, "its label was the one dropped"
    session.label("c", 1)                                            # a held label replaced by a newer one
    assert session.duplicate_labels == 1 and session.held == 2
    session.predict("c", x)
    assert session.learner.trained == [1, 1]

    none = DelayedLabels(Counting(), schema)
    assert not none.label("a", 1) and none.unknown == 1 and none.held == 0


def test_event_time_arrival_and_label_time():
    schema = Schema(["v"], ["ok", "fail"])
    x = Instance.from_array(schema, [1.0])
    session = DelayedLabels(Counting(), schema, max_delay=10.0, max_age=3)
    session.predict("late", x, timestamp=100.0)
    session.predict("old", x, timestamp=95.0)                        # arrives second, happened first
    assert session.watermark == 100.0 and session.pending == 2
    assert session.label("old", 1, timestamp=104.0) and session.mean_delay == 9.0, "delay from the time of the event, not of its arrival"
    session.predict("b", x, timestamp=101.0)
    session.predict("c", x, timestamp=102.0)
    session.predict("d", x, timestamp=103.0)                         # the fourth arrival after "late": max_age counts arrivals
    assert session.expired == 1 and not session.label("late", 1, timestamp=104.0)
    session.predict("e", x, timestamp=112.5)                         # time moves on: "b" and "c" are more than 10 old
    assert session.expired == 3 and session.pending == 2 and session.watermark == 112.5
    assert not session.label("d", 1, timestamp=113.5), "the label was received 10.5 after the event"
    with pytest.raises(ValueError, match="needs a timestamp"):
        session.predict("f", x)


# -- the position of the source ------------------------------------------------------------------------
def test_streams_say_where_they_are_and_go_back_there(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] > 0).astype(int)
    schema = Schema(["a", "b"], ["no", "yes"])
    path = tmp_path / "rows.csv"
    path.write_text("a,b,class\n" + "\n".join(f"{float(a)!r},{float(b)!r},{['no', 'yes'][c]}" for (a, b), c in zip(X, y)) + "\n")
    for stream in (NumpyStream(X, y), IterableStream(schema, [(X[:128], y[:128]), (X[128:], y[128:])]), CSVChunkStream(path, schema, chunk_size=64)):
        for _ in range(170):
            stream.next_instance()
        assert stream.position == 170
        expected = stream.next_instance()
        stream.seek(40)
        assert stream.position == 40 and list(stream.next_instance().x) == list(X[40])
        stream.seek(170)
        again = stream.next_instance()
        assert list(again.x) == list(expected.x) == list(X[170]) and again.y_index == y[170]
        stream.seek(300)
        assert not stream.has_more_instances()
    once = IterableStream(schema, iter(zip(X, y)))
    once.seek(10)
    assert once.position == 10 and list(once.next_instance().x) == list(X[10])
    with pytest.raises(ValueError, match="cannot restart"):
        once.seek(3)
    with pytest.raises(ValueError):
        NumpyStream(X, y).seek(301)

    # an evaluation stopped at a position and continued from it sees the rest of the stream
    stream = NumpyStream(X, y)
    model = NaiveBayes(stream.get_schema())
    first = prequential_evaluation(stream, model, max_instances=120)
    stream.seek(first.cumulative.get_instances_seen())
    rest = prequential_evaluation(stream, model, restart_stream=False)
    assert rest.cumulative.get_instances_seen() == 180


def test_a_damaged_checkpoint_or_a_learner_for_other_data_is_refused(tmp_path):
    from fugaxml.regressor import FIMTDD

    schema = Schema(["a", "b"], ["ok", "fail"])
    session = DelayedLabels(NaiveBayes(schema), schema, max_pending=50)
    rng = np.random.default_rng(0)
    for i in range(60):
        session.predict(i, Instance.from_array(schema, rng.normal(size=2)))
    good = tmp_path / "good"
    session.save_checkpoint(good)

    def copy(name, file, change):
        import shutil
        folder = tmp_path / name
        shutil.copytree(good, folder)
        change(folder / file)
        return folder

    def cut(path):
        with open(path, "r+b") as f:
            f.truncate(30)

    def without_format(path):
        state = pickle.loads(path.read_bytes())
        del state["format"]
        path.write_bytes(pickle.dumps(state))
        os.remove(path.parent / "MANIFEST.json")   # edited by hand: read as a checkpoint of before 0.9

    with pytest.raises(ValueError, match="damaged or incomplete"):
        DelayedLabels.from_checkpoint(copy("cut-session", "session.pkl", cut))
    with pytest.raises(ValueError, match="damaged or incomplete"):
        DelayedLabels.from_checkpoint(copy("cut-learner", "learner.ckpt", cut))
    with pytest.raises(ValueError, match="not a DelayedLabels checkpoint"):
        DelayedLabels.from_checkpoint(copy("no-format", "session.pkl", without_format))
    regression = Schema(["a", "b"], None, target_name="t")
    with pytest.raises(ValueError, match="built for 2 features, a number; the session is of 2 features, 2 classes"):
        DelayedLabels.from_checkpoint(copy("other-learner", "learner.ckpt", lambda path: (path.write_bytes(pickle.dumps(FIMTDD(regression))), os.remove(path.parent / "MANIFEST.json"))))
    with pytest.raises(ValueError, match="built for 3 features, 3 classes"):
        DelayedLabels.from_checkpoint(good, learner=NaiveBayes(Schema(["a", "b", "c"], ["x", "y", "z"])))
    assert DelayedLabels.from_checkpoint(good, learner=NaiveBayes(schema)).pending == 50
    assert DelayedLabels.from_checkpoint(good, learner=Threshold(70.0)).pending == 50, "a learner of your own, without a schema, is taken as it is"
