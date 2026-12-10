"""OnlineInContextLearner. The in-context estimators here are scikit-learn's
nearest neighbours (which also predict from a stored set of rows), so the
tests need no download; TabICL runs when it is installed."""
import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor  # noqa: E402

from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import OnlineInContextLearner  # noqa: E402
from fugaxml.foundation.replay import ClassBalancedReplay  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402


def blobs(n=600, classes=2, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, classes, n)
    return rng.normal(size=(n, 4)) + 4.0 * y[:, None], y.astype(np.int64)


def run(learner, stream):
    hits = []
    for instance in stream:
        hits.append(learner.predict(instance) == instance.y_index)
        learner.train(instance)
    return np.array(hits)


def test_learns_from_a_bounded_context():
    X, y = blobs()
    stream = NumpyStream(X, y)
    learner = OnlineInContextLearner(stream.get_schema(), KNeighborsClassifier(3), context_size=100, refit_every=16)
    hits = run(learner, stream)
    assert hits[50:].mean() > 0.97
    t = learner.telemetry
    assert len(learner.context) == 100 and t["context"] <= 100
    assert 600 // 16 - 2 <= t["fits"] <= 600 // 16 + 8, "one fit per refit_every instances, a few more at the start"
    assert t["predictions"] == 600 and t["drifts"] == 0


def test_before_and_with_little_context():
    X, y = blobs(classes=3)
    stream = NumpyStream(X, y)
    learner = OnlineInContextLearner(stream.get_schema(), KNeighborsClassifier(1))
    instances = list(stream)
    assert learner.predict_proba(instances[0]) == pytest.approx([1 / 3] * 3), "no context: no opinion"
    only = [i for i in instances if i.y_index == 2][:3]
    for i in only:
        learner.train(i)
    assert learner.predict_proba(instances[0]) == pytest.approx([0, 0, 1]) and learner.telemetry["fits"] == 0, "one class: no model needed"
    learner.train(next(i for i in instances if i.y_index == 0))
    # Classes 0 and 2 are in the context, class 1 is not: the columns still follow the schema.
    for i in instances[:40]:
        p = learner.predict_proba(i)
        assert p.shape == (3,) and p[1] == 0 and p.sum() == pytest.approx(1)
    assert learner.predict(next(i for i in instances if i.y_index == 0)) == 0


def test_batch_predictions_equal_single_ones():
    X, y = blobs()
    stream = NumpyStream(X, y)
    learner = OnlineInContextLearner(stream.get_schema(), KNeighborsClassifier(3), context=ClassBalancedReplay(60))
    instances = list(stream)
    for i in instances[:200]:
        learner.train(i)
    single = np.stack([learner.predict_proba(i) for i in instances[200:260]])
    assert np.array_equal(single, learner.predict_proba_batch(X[200:260]))
    assert np.array_equal(single.argmax(1), learner.predict_batch(X[200:260]))
    assert len(learner.context) <= 60


def test_drift_detector_empties_the_context():
    X, y = blobs(1200)
    y[600:] = 1 - y[600:]  # the labels swap
    stream = NumpyStream(X, y)
    plain = OnlineInContextLearner(stream.get_schema(), KNeighborsClassifier(3), context_size=500, refit_every=8)
    plain_hits = run(plain, stream)
    stream.restart()
    aware = OnlineInContextLearner(stream.get_schema(), KNeighborsClassifier(3), context_size=500, refit_every=8, detector=ADWIN(), keep_on_drift=16)
    hits = run(aware, stream)
    assert aware.telemetry["drifts"] >= 1 and 600 < aware.events[0]["instance"] < 700 and aware.events[0]["kept"] == 16
    assert hits[600:900].mean() > plain_hits[600:900].mean() + 0.2, "old labels leave the context at once instead of after 500 instances"


def test_regression_and_errors():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = 3.0 * X[:, 0] + 10.0
    stream = NumpyStream(X, y, target_type="numeric")
    schema = stream.get_schema()
    learner = OnlineInContextLearner(schema, KNeighborsRegressor(3), context_size=200, refit_every=8)
    errors = []
    for instance in stream:
        errors.append(abs(learner.predict(instance) - instance.y_value))
        learner.train(instance)
    assert errors[0] == abs(y[0]) and np.mean(errors[100:]) < 1.0
    assert learner.predict_batch(X[:5]).shape == (5,)
    with pytest.raises(ValueError, match="classification"):
        learner.predict_proba_batch(X[:5])
    with pytest.raises(ValueError, match="predict_proba"):
        OnlineInContextLearner(NumpyStream(*blobs()).get_schema(), object())
    with pytest.raises(ValueError):
        OnlineInContextLearner(schema, KNeighborsRegressor(3), refit_every=0)


def test_regression_drift_with_a_causal_error_scale():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 3))
    y = 1000.0 * (3.0 * X[:, 0] + 10.0)   # a large scale: the raw error would be far outside what a detector expects
    y[600:] = 1000.0 * (-3.0 * X[600:, 1] - 5.0)
    stream = NumpyStream(X, y, target_type="numeric")

    class Recorder(ADWIN):
        fed = None

        def add_element(self, value):
            self.fed = (self.fed or []) + [value]
            super().add_element(value)

    learner = OnlineInContextLearner(stream.get_schema(), KNeighborsRegressor(3), context_size=400, refit_every=8, detector=Recorder(), keep_on_drift=32)
    errors = []
    for instance in stream:
        errors.append(abs(learner.predict(instance) - instance.y_value))
        learner.train(instance)
    fed = np.array(learner.detector.fed)
    assert len(fed) == 1198, "no scale is known before two targets: those errors are not given to the detector"
    assert np.isclose(fed[0], errors[2] / np.std(y[:2], ddof=1)), "scaled by the targets before this one only"
    assert np.median(fed[100:598]) < 0.5, "errors are in units of the target's spread"
    assert learner.events and 600 < learner.events[0]["instance"] < 700 and learner.events[0]["kept"] == 32
    plain = OnlineInContextLearner(stream.get_schema(), KNeighborsRegressor(3), context_size=400, refit_every=8)
    plain_errors = [(abs(plain.predict(i) - i.y_value), plain.train(i))[0] for i in NumpyStream(X, y, target_type="numeric")]
    assert np.mean(errors[650:800]) < np.mean(plain_errors[650:800]), "dropping the old context recovers sooner"


def test_checkpoint_resumes_as_if_never_stopped(tmp_path):
    X, y = blobs(900, classes=3)
    y[450:] = (y[450:] + 1) % 3
    stream = NumpyStream(X, y)
    instances = list(stream)
    build = lambda: OnlineInContextLearner(stream.get_schema(), KNeighborsClassifier(1), context=ClassBalancedReplay(90, seed=4), refit_every=16, detector=ADWIN(), keep_on_drift=16)  # noqa: E731
    whole = build()
    expected = [(whole.predict_proba(i), whole.train(i))[0] for i in instances]
    first = build()
    got = [(first.predict_proba(i), first.train(i))[0] for i in instances[:517]]  # in the middle of a refit interval
    first.save_checkpoint(tmp_path / "context.pkl")
    resumed = OnlineInContextLearner.from_checkpoint(tmp_path / "context.pkl", KNeighborsClassifier(1))
    got += [(resumed.predict_proba(i), resumed.train(i))[0] for i in instances[517:]]
    assert whole.telemetry["drifts"] >= 1
    assert np.array_equal(np.stack(expected), np.stack(got))
    assert resumed.events == whole.events and resumed.telemetry["fits"] == whole.telemetry["fits"]
    with pytest.raises(ValueError, match="KNeighborsClassifier"):
        OnlineInContextLearner.from_checkpoint(tmp_path / "context.pkl", KNeighborsRegressor(3))


def test_tabicl():
    tabicl = pytest.importorskip("tabicl")
    X, y = blobs(300, classes=3)
    stream = NumpyStream(X, y)
    learner = OnlineInContextLearner(stream.get_schema(), tabicl.TabICLClassifier(n_estimators=1), context_size=128)
    for instance in list(stream)[:150]:
        learner.train(instance)
    assert (learner.predict_batch(X[150:]) == y[150:]).mean() > 0.95
