"""Input that must be refused before it damages a model: infinite values and a threshold out of range."""
import os
import pickle
import sys

import numpy as np
import pytest

from fugaxml import anomaly, classifier, regressor
from fugaxml.evaluation import DelayedLabels, prequential_evaluation
from fugaxml.stream import NumpyStream, Schema

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "docs", "reports", "capabilities"))
import probe  # noqa: E402

sys.path.pop(0)

LEARNERS = ([("classifier", name) for name in probe.public(classifier, "Classifier")] + [("regressor", name) for name in probe.public(regressor, "Regressor")]
            + [("multilabel", name) for name in ("BinaryRelevance", "ClassifierChain", "EnsembleOfChains", "OnlineThresholds")])
SCHEMAS = {"classifier": probe.CS, "regressor": probe.RS, "multilabel": probe.MS}


@pytest.mark.parametrize("kind,name", LEARNERS)
def test_an_infinite_value_is_refused_and_the_model_stays_as_it_was(kind, name):
    schema = SCHEMAS[kind]
    learner = probe.make_for(kind, name, schema)
    for i in range(100):
        learner.train(probe.instance(kind, schema, probe.X[i], i))
    before = pickle.dumps(learner)
    for value in (np.inf, -np.inf):
        bad = probe.X[0].copy()
        bad[1] = value
        with pytest.raises(ValueError, match="infinite"):
            learner.predict(probe.instance(kind, schema, bad, 0))
        with pytest.raises(ValueError, match="infinite"):
            learner.train(probe.instance(kind, schema, bad, 0))
    assert pickle.dumps(learner) == before
    missing = probe.X[0].copy()
    missing[1] = np.nan
    learner.train(probe.instance(kind, schema, missing, 0))  # a missing value is still a value the learner takes


@pytest.mark.parametrize("kind,name", [pair for pair in LEARNERS if pair[0] != "multilabel"])
def test_an_infinite_value_is_refused_in_blocks(kind, name):
    X = probe.X[:, :4].copy()
    X[150, 2] = np.inf
    stream = NumpyStream(X, probe.YC if kind == "classifier" else probe.YR, target_type="categorical" if kind == "classifier" else "numeric", feature_names=probe.NAMES[:4])
    with pytest.raises(ValueError, match="infinite"):
        prequential_evaluation(stream, probe.make_for(kind, name, stream.get_schema()), window_size=100, batch_size=64)


def test_the_array_calls_say_where_the_infinite_value_is():
    import fugaxml

    X = np.random.default_rng(0).normal(size=(50, 3))
    y = (X[:, 0] > 0).astype(np.uint32)
    X[31, 2] = -np.inf
    for model, target in ((fugaxml.HoeffdingTree(3, 2), y), (regressor.FIMTDD(Schema(["a", "b", "c"], None, target_name="t")).native, X[:, 1].copy())):
        for call in (lambda: model.learn(X, target), lambda: model.predict(X), lambda: model.prequential(X, target), lambda: model.predict_one(X[31])):
            with pytest.raises(ValueError, match="feature 2 at row (31|0) is infinite"):
                call()
        model.learn(X[:31], target[:31])


def test_a_session_keeps_working_after_a_reading_with_an_infinite_value():
    schema = Schema(["a", "b"], ["ok", "fail"])
    session = DelayedLabels(classifier.NaiveBayes(schema), schema, max_pending=10)
    from fugaxml.core import Instance
    session.predict("one", Instance.from_array(schema, np.array([0.1, 0.2])))
    with pytest.raises(ValueError, match="infinite"):
        session.predict("two", Instance.from_array(schema, np.array([np.inf, 0.2])))
    assert session.pending == 1 and not session.label("two", 1) and session.label("one", 1)
    assert session.labelled == 1 and session.unknown == 1


@pytest.mark.parametrize("threshold", [-0.1, 1.1, 7, float("nan"), float("inf")])
def test_half_space_trees_refuses_a_threshold_outside_0_to_1(threshold):
    with pytest.raises(ValueError, match=r"anomaly_threshold must be in \[0, 1\]"):
        anomaly.HalfSpaceTrees(probe.CS, anomaly_threshold=threshold)


def test_half_space_trees_takes_the_ends_of_the_range():
    for threshold in (0, 0.5, 1):
        assert anomaly.HalfSpaceTrees(probe.CS, anomaly_threshold=threshold).anomaly_threshold == threshold
