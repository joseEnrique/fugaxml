"""Multi-label classification: the vector-target contract, the metrics and
the foundation learners (docs/multi-label.md)."""
import numpy as np
import pytest

from fugaxml.classifier import HoeffdingTree
from fugaxml.core import MultiLabelInstance
from fugaxml.evaluation import DelayedLabels, MultiLabelEvaluator, MultiLabelWindowedEvaluator, prequential_evaluation
from fugaxml.stream import MultiLabelNumpyStream, MultiLabelSchema, NumpyStream


def data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    return X, np.stack([X[:, 0] > 0, X[:, 1] > 0, X[:, 0] + X[:, 1] > 1], axis=1).astype(int)


def test_the_contract_is_explicit_and_not_the_multiclass_one():
    X, Y = data()
    stream = MultiLabelNumpyStream(X, Y, label_names=["a", "b", "c"])
    schema = stream.get_schema()
    assert schema.is_multilabel() and not schema.is_classification() and not schema.is_regression()
    assert schema.get_num_labels() == 3 and schema.label_names == ["a", "b", "c"]
    with pytest.raises(ValueError, match="get_num_labels"):
        schema.get_num_classes()
    assert not NumpyStream(X, Y[:, 0]).get_schema().is_multilabel()
    instance = stream.next_instance()
    assert isinstance(instance, MultiLabelInstance) and instance.y_labels.tolist() == Y[0].tolist()
    assert not schema.is_compatible_with(MultiLabelSchema(schema.feature_names, ["a", "b"]))
    assert not schema.is_compatible_with(NumpyStream(X, Y[:, 0]).get_schema())
    for bad in ([1, 0], [1, 0, 2], [[1, 0, 1]]):
        with pytest.raises(ValueError, match="0 or 1"):
            MultiLabelInstance.from_array(schema, X[0], bad)
    with pytest.raises(ValueError):
        MultiLabelNumpyStream(X, Y * 2)
    with pytest.raises(ValueError):
        MultiLabelNumpyStream(X, Y[:, 0])
    with pytest.raises(Exception):
        HoeffdingTree(schema)  # a one-class-per-instance learner refuses the schema


def test_metrics_by_hand_and_undefined_cases():
    ev = MultiLabelEvaluator()
    assert np.isnan(ev.macro_f1()) and np.isnan(ev.hamming_loss())
    #        truth        prediction
    rows = [([1, 0, 0], [1, 0, 0]),
            ([1, 1, 0], [0, 1, 0]),
            ([0, 1, 0], [1, 1, 0]),
            ([1, 0, 0], None)]            # no prediction: all zeros
    for y, p in rows:
        ev.update(y, p)
    # label 0: tp 1, fp 1, fn 2 -> F1 2/5; label 1: tp 2 -> F1 1; label 2: never positive -> no F1
    assert np.allclose(ev.per_label_f1()[:2], [40.0, 100.0]) and np.isnan(ev.per_label_f1()[2])
    assert np.isclose(ev.macro_f1(), 70.0), "the label without positives is left out, not counted as 0"
    assert np.isclose(ev.micro_f1(), 100 * 2 * 3 / (2 * 3 + 1 + 2))
    assert np.isclose(ev.hamming_loss(), 100 * 3 / 12) and ev.exact_match() == 25.0
    assert ev.metrics_header() == ["instances", "macro_f1", "micro_f1", "hamming_loss", "exact_match"]
    none = MultiLabelEvaluator()
    none.update([0, 0], [0, 0])
    assert np.isnan(none.macro_f1()) and np.isnan(none.micro_f1()) and none.hamming_loss() == 0.0 and none.exact_match() == 100.0
    with pytest.raises(ValueError):
        ev.update([1, 0, 0], [1, 0])
    with pytest.raises(ValueError):
        ev.update([1, 0, 2], [1, 0, 0])

    windowed = MultiLabelWindowedEvaluator(window_size=2)
    for y, p in rows:
        windowed.update(y, p)
    assert windowed.exact_match() == [50.0, 0.0] and len(windowed.result_windows) == 2


class Threshold:
    """Predicts label i when feature i is positive (right for two labels of three)."""

    def predict(self, instance):
        return (instance.x[:3] > 0).astype(np.int64)

    def train(self, instance):
        pass


def test_prequential_evaluation_and_delayed_labels():
    X, Y = data()
    stream = MultiLabelNumpyStream(X, Y)
    results = prequential_evaluation(stream, Threshold(), window_size=100, store_predictions=True, store_y=True)
    truth, predicted = results.ground_truth_y(), results.predictions()
    assert truth.shape == predicted.shape == (300, 3) and np.array_equal(truth, Y)
    assert np.isclose(results.cumulative.hamming_loss(), 100 * (truth != predicted).mean())
    assert np.isclose(results.cumulative.exact_match(), 100 * (truth == predicted).all(axis=1).mean())
    assert results.cumulative.per_label_f1()[0] == 100.0 and len(results.windowed.macro_f1()) == 3
    assert prequential_evaluation(stream, Threshold(), batch_size=32).protocol == "blocks of 32"

    session = DelayedLabels(Threshold(), stream.get_schema())
    instances = list(MultiLabelNumpyStream(X, Y))
    for i, instance in enumerate(instances[:10]):
        session.predict(i, instance)
    assert session.label(7, Y[7]) and session.label(2, Y[2]) and session.evaluator.instances_seen == 2
    with pytest.raises(ValueError, match="0 or 1"):
        session.label(3, [1, 2, 3])


# -- foundation learners ---------------------------------------------------------------
def test_foundation_learners_on_several_labels(tmp_path):
    pytest.importorskip("chronos")
    import torch

    from fugaxml.drift.detectors import ADWIN
    from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner
    from fugaxml.foundation.replay import ClassBalancedReplay, PrioritizedReplay

    from test_foundation import TINY, windows

    X, y = windows(500)
    rising = (X[:, -1] > X[:, 0]).astype(int)
    Y = np.stack([y, 1 - y, rising, np.zeros(len(y), dtype=int)], axis=1)  # the last label never happens
    stream = MultiLabelNumpyStream(X, Y)
    model = lambda: FoundationModel.from_pretrained(TINY, backend="torch")  # noqa: E731

    torch.manual_seed(0)
    learner = OnlineAdapterLearner(stream.get_schema(), model(), adapter=LoRA(rank=2), learning_rate=1e-2, update_every=16,
                                   replay=PrioritizedReplay(128), distill=0.5)
    results = prequential_evaluation(stream, learner, window_size=100)
    last = results.windowed.result_windows[-1]
    assert last[3] < 20 and results.windowed.macro_f1()[-1] > 70, "it learns the labels (Hamming loss below 20 % at the end)"
    instance = next(iter(MultiLabelNumpyStream(X, Y)))
    proba = learner.predict_proba(instance)
    assert proba.shape == (4,) and ((0 <= proba) & (proba <= 1)).all() and not np.isclose(proba.sum(), 1.0), "one probability per label"
    assert learner.predict(instance).tolist() == (proba >= 0.5).astype(int).tolist()
    assert np.array_equal(learner.predict_batch(X[:8]), (learner.predict_proba_batch(X[:8]) >= 0.5).astype(int))
    learner.thresholds = np.array([0.0, 1.1, 0.5, 0.5])
    assert learner.predict(instance)[:2].tolist() == [1, 0], "a threshold per label"

    learner.save_checkpoint(tmp_path / "ml.pt")
    resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "ml.pt")
    assert np.array_equal(resumed.predict_proba(instance), proba)
    assert resumed.thresholds.tolist() == [0.0, 1.1, 0.5, 0.5]

    with pytest.raises(ValueError, match="ClassBalancedReplay"):
        OnlineAdapterLearner(stream.get_schema(), model(), replay=ClassBalancedReplay(64))

    Y2 = Y.copy()
    Y2[250:, :2] = 1 - Y2[250:, :2]  # two labels swap half way
    drifting = MultiLabelNumpyStream(X, Y2)
    aware = DriftAwareFoundationLearner(drifting.get_schema(), model(), ADWIN(), "continuous", update_every=16)
    prequential_evaluation(drifting, aware)
    assert aware.events and 250 < aware.events[0]["instance"] < 400, "the Hamming error of each instance is the drift signal"
