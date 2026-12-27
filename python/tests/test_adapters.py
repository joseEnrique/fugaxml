"""Models of River, scikit-learn, PySAD and PyOD behind FugaxML's interface."""
import pickle
import warnings

import numpy as np
import pytest

from fugaxml.adapters import (PyODDetector, PySADDetector, RiverAnomalyDetector, RiverClassifier, RiverRegressor, SKLearnClassifier,
                              SKLearnRegressor)
from fugaxml.alerts import ConformalScoreCalibrator, StaticThreshold
from fugaxml.core import Instance, LabeledInstance
from fugaxml.evaluation import prequential_evaluation, prequential_evaluation_anomaly
from fugaxml.preprocessing import Imputer, Pipeline, StandardScaler
from fugaxml.stream import NumpyStream, Schema


def classes(n=2000):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 5))
    return X, (X[:, 0] + X[:, 1] > 0).astype(int), rng


def anomalies(n=2500):
    rng = np.random.default_rng(0)
    X = rng.random(size=(n, 4))
    y = (rng.random(n) < 0.02).astype(int)
    X[y == 1] = X[y == 1] * 0.2 + 0.9
    return X, y


def test_a_river_classifier_predicts_as_in_rivers_own_loop():
    tree = pytest.importorskip("river.tree")
    X, y, _ = classes()
    stream = NumpyStream(X, y)
    schema = stream.get_schema()
    model, expected = tree.HoeffdingTreeClassifier(), []
    for x, target in zip(X, y):
        record = {f"attrib_{i}": float(v) for i, v in enumerate(x)}
        expected.append(model.predict_one(record))
        model.learn_one(record, int(target))
    results = prequential_evaluation(stream, RiverClassifier(schema, tree.HoeffdingTreeClassifier()), store_predictions=True)
    assert expected[0] is None and [int(p) for p in results.predictions()[1:]] == [int(p) for p in expected[1:]]
    assert results.cumulative.accuracy() > 90

    learner = RiverClassifier(schema, tree.HoeffdingTreeClassifier())
    assert learner.predict(Instance(schema, X[0])) is None, "no answer before learning"
    for x, target in zip(X[:300], y[:300]):
        learner.train(LabeledInstance(schema, x, int(target)))
    proba = learner.predict_proba(Instance(schema, X[0]))
    assert proba.shape == (2,) and proba.sum() == pytest.approx(1) and str(learner) == "RiverClassifier(HoeffdingTreeClassifier)"
    assert pickle.loads(pickle.dumps(learner)).predict(Instance(schema, X[0])) == learner.predict(Instance(schema, X[0]))
    with pytest.raises(TypeError, match="no learn_one"):
        RiverClassifier(schema, object())


def test_river_gets_categories_by_name_and_no_missing_values():
    schema = Schema(["v", "kind"], ["0", "1"], {"kind": ["x", "y"]})

    class Recorder:
        def learn_one(self, x, y):
            self.seen = (x, y)

        def predict_one(self, x):
            return True  # some binary classifiers of River answer with a bool

    learner = RiverClassifier(schema, Recorder())
    learner.train(LabeledInstance(schema, np.array([1.5, 1.0]), 1))
    assert learner.model.seen == ({"v": 1.5, "kind": "y"}, 1)
    learner.train(LabeledInstance(schema, np.array([np.nan, 7.0]), 0))
    assert learner.model.seen == ({}, 0), "a missing value and an undeclared category are left out"
    assert learner.predict(Instance(schema, np.array([1.5, 1.0]))) == 1


def test_river_regressor_and_anomaly_detector():
    linear_model, preprocessing = pytest.importorskip("river.linear_model"), pytest.importorskip("river.preprocessing")
    anomaly = pytest.importorskip("river.anomaly")
    X, _, _ = classes()
    stream = NumpyStream(X, 3 * X[:, 0] + X[:, 2], target_type="numeric")
    learner = RiverRegressor(stream.get_schema(), preprocessing.StandardScaler() | linear_model.LinearRegression())
    assert prequential_evaluation(stream, learner).cumulative.metrics_dict()["r2"] > 0.95

    X, y = anomalies()
    stream = NumpyStream(X, y)
    detector = RiverAnomalyDetector(stream.get_schema(), anomaly.HalfSpaceTrees(seed=1))
    assert prequential_evaluation_anomaly(stream, detector).cumulative.auc() > 0.8
    with pytest.raises(ValueError, match="regression schema"):
        RiverRegressor(stream.get_schema(), linear_model.LinearRegression())


def test_a_scikit_learn_estimator_learns_with_partial_fit():
    linear = pytest.importorskip("sklearn.linear_model")
    X, y, _ = classes()
    stream = NumpyStream(X, y)
    schema = stream.get_schema()

    # One call to partial_fit per instance: the estimator ends as if it had been fed by hand.
    learner = SKLearnClassifier(schema, linear.SGDClassifier(loss="log_loss", random_state=0))
    assert learner.predict(Instance(schema, X[0])) is None and not learner.predict_proba(Instance(schema, X[0])).any()
    by_hand = linear.SGDClassifier(loss="log_loss", random_state=0)
    for x, target in zip(X[:400], y[:400]):
        learner.train(LabeledInstance(schema, x, int(target)))
        by_hand.partial_fit(x[None, :], [int(target)], classes=[0, 1])
    assert np.array_equal(learner.model.coef_, by_hand.coef_)
    assert learner.predict(Instance(schema, X[0])) == by_hand.predict(X[:1])[0]
    assert learner.predict_proba(Instance(schema, X[0])) == pytest.approx(by_hand.predict_proba(X[:1])[0])
    assert learner.predict_batch(X[:50]).tolist() == by_hand.predict(X[:50]).tolist()

    batched = SKLearnClassifier(schema, linear.SGDClassifier(random_state=0), batch_size=32)
    for x, target in zip(X[:40], y[:40]):
        batched.train(LabeledInstance(schema, x, int(target)))
    assert len(batched._pending) == 8
    batched.flush()
    assert not batched._pending

    for learner in (SKLearnClassifier(schema, linear.SGDClassifier(random_state=0)),
                    Pipeline(schema, Imputer, StandardScaler, lambda s: SKLearnClassifier(s, linear.SGDClassifier(random_state=0), batch_size=16))):
        stream.restart()
        assert prequential_evaluation(stream, learner).cumulative.accuracy() > 90
    stream.restart()
    assert prequential_evaluation(stream, SKLearnClassifier(schema, linear.SGDClassifier(random_state=0)), batch_size=100).cumulative.accuracy() > 90

    # A class that has not appeared yet is known to the estimator from the first fit.
    three = Schema([f"f{i}" for i in range(5)], ["a", "b", "c"])
    learner = SKLearnClassifier(three, linear.SGDClassifier(random_state=0))
    learner.train(LabeledInstance(three, X[0], 0))
    assert learner.model.classes_.tolist() == [0, 1, 2] and learner.predict_proba is not None
    learner.train(LabeledInstance(three, X[1], 2))

    numbers = NumpyStream(X, 3 * X[:, 0] + X[:, 2], target_type="numeric")
    regressor = SKLearnRegressor(numbers.get_schema(), linear.SGDRegressor(random_state=0))
    assert prequential_evaluation(numbers, regressor).cumulative.metrics_dict()["r2"] > 0.9
    with pytest.raises(TypeError, match="partial_fit"):
        from sklearn.ensemble import RandomForestClassifier
        SKLearnClassifier(schema, RandomForestClassifier())


def test_a_pysad_model_scores_as_in_its_own_loop():
    models = pytest.importorskip("pysad.models")
    X, y = anomalies()
    stream = NumpyStream(X, y)
    schema = stream.get_schema()

    def build():
        np.random.seed(0)  # PySAD draws its trees from NumPy's global generator
        return models.HalfSpaceTrees(feature_mins=np.zeros(4), feature_maxes=np.ones(4))

    model, expected = build(), []
    for x in X[:600]:
        expected.append(float(model.score_partial(x)))
        model.fit_partial(x)
    detector = PySADDetector(schema, build())
    got = [detector.score_then_train(Instance(schema, x)) for x in X[:600]]
    assert got == expected
    assert prequential_evaluation_anomaly(stream, PySADDetector(schema, build())).cumulative.auc() > 0.8


def test_a_pyod_detector_is_refitted_on_a_window():
    iforest = pytest.importorskip("pyod.models.iforest")
    X, y = anomalies()
    stream = NumpyStream(X, y)
    schema = stream.get_schema()
    detector = PyODDetector(schema, iforest.IForest(random_state=0), window_size=500, refit_every=250)
    for x in X[:249]:
        detector.train(Instance(schema, x))
    assert detector.score_instance(Instance(schema, X[0])) == 0.0, "no fit yet"
    detector.train(Instance(schema, X[249]))
    by_hand = iforest.IForest(random_state=0).fit(X[:250])
    assert detector.score_instance(Instance(schema, X[300])) == pytest.approx(by_hand.decision_function(X[300:301])[0])
    for x in X[250:1000]:
        detector.train(Instance(schema, x))
    by_hand = iforest.IForest(random_state=0).fit(X[500:1000])  # the last 500
    assert detector.score_instance(Instance(schema, X[300])) == pytest.approx(by_hand.decision_function(X[300:301])[0])
    assert len(detector._window) == 500

    assert prequential_evaluation_anomaly(stream, PyODDetector(schema, iforest.IForest(random_state=0), 500, 250)).cumulative.auc() > 0.9
    # It composes like FugaxML's own detectors.
    pipeline = PyODDetector(schema, iforest.IForest(random_state=0), 500, 250) | ConformalScoreCalibrator(500) | StaticThreshold(0.99)
    alerts = np.array([pipeline.update(Instance(schema, x)).alert for x in X])
    assert 0 < alerts.sum() < 0.05 * len(X) and y[alerts].mean() > 0.5, "most alerts are true anomalies"
    with pytest.raises(ValueError):
        PyODDetector(schema, iforest.IForest(), refit_every=1)
