"""Block evaluation and delayed labels (docs/evaluation-protocols.md)."""
import numpy as np
import pytest

from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import DelayedLabels, prequential_evaluation
from fugaxml.stream import NumpyStream


def stream(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    return NumpyStream(X, (X[:, 0] > 0).astype(np.int64))


class Spy:
    """Predicts how many instances it has learned, and logs the order of calls."""

    def __init__(self, batch=False):
        self.log, self.learned = [], 0
        if batch:
            self.predict_batch = self._predict_batch

    def predict(self, instance):
        self.log.append("p")
        return self.learned % 2

    def _predict_batch(self, X):
        self.log.append(f"P{len(X)}")
        return [self.learned % 2] * len(X)

    def train(self, instance):
        self.log.append("t")
        self.learned += 1


@pytest.mark.parametrize("batch", [False, True])
def test_a_block_is_predicted_before_any_of_its_labels_is_learned(batch):
    spy = Spy(batch)
    results = prequential_evaluation(stream(10), spy, batch_size=4, store_predictions=True)
    expected = ["P4", "tttt", "P4", "tttt", "P2", "tt"] if batch else ["pppp", "tttt", "pppp", "tttt", "pp", "tt"]
    assert "".join(spy.log) == "".join(expected)
    assert results.predictions().tolist() == [0] * 4 + [0] * 4 + [0, 0], "each prediction saw only the labels before its block"
    assert results.protocol == "blocks of 4"


def test_protocols_are_named_and_the_default_is_unchanged():
    s = stream()
    fast = prequential_evaluation(s, HoeffdingTree(s.get_schema()))
    slow = prequential_evaluation(s, HoeffdingTree(s.get_schema()), optimise=False)
    blocks = prequential_evaluation(s, HoeffdingTree(s.get_schema()), batch_size=50)
    assert fast.protocol == slow.protocol == "instance" and blocks.protocol == "blocks of 50"
    assert fast.cumulative.accuracy() == slow.cumulative.accuracy()
    assert blocks.cumulative.accuracy() < fast.cumulative.accuracy(), "later labels reach the model later"
    assert blocks.cumulative.instances_seen == 400
    with pytest.raises(ValueError, match="batch_size"):
        prequential_evaluation(s, HoeffdingTree(s.get_schema()), batch_size=0)


def test_block_evaluation_of_a_regressor():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 2))
    s = NumpyStream(X, X[:, 0] * 2.0, target_type="numeric")
    spy = Spy(batch=True)
    results = prequential_evaluation(s, spy, batch_size=25)
    assert "".join(spy.log) == "P25" + "t" * 25 + "P25" + "t" * 25 + "P10" + "t" * 10 and results.protocol == "blocks of 25"


# -- delayed labels ------------------------------------------------------------------
def test_delayed_labels_out_of_order_identical_rows_and_no_double_counting():
    s = NumpyStream(np.ones((6, 2)), np.array([0, 1, 0, 1, 0, 1]))  # six observations with the same values
    instances = list(s)
    spy = Spy()
    session = DelayedLabels(spy, s.get_schema())
    predictions = {}
    for key in ("a", "b", "c"):
        predictions[key] = session.predict(key, instances[0])
    assert predictions == {"a": 0, "b": 0, "c": 0} and session.pending == 3
    assert session.label("c", 1) and session.label("a", 0)        # out of order
    assert spy.learned == 2 and "".join(spy.log) == "ppptt", "labelling does not predict again"
    assert not session.label("a", 0), "a second label for the same observation is ignored"
    assert not session.label("never-seen", 1)
    assert session.unknown == 2 and session.labelled == 2 and session.pending == 1
    assert session.evaluator.instances_seen == 2 and session.evaluator.accuracy() == 50.0, "scored with the original predictions (0, 0)"
    with pytest.raises(ValueError, match="already waiting"):
        session.predict("b", instances[0])


def test_delayed_labels_memory_is_bounded_and_expired_labels_are_ignored():
    s = stream(50)
    instances = list(s)
    spy = Spy()
    session = DelayedLabels(spy, s.get_schema(), max_pending=5)
    for i, instance in enumerate(instances):
        session.predict(i, instance)
    assert session.pending == 5 and session.expired == 45
    assert not session.label(0, 1) and session.label(49, 1) and spy.learned == 1

    aged = DelayedLabels(Spy(), s.get_schema(), max_age=3)
    for i, instance in enumerate(instances[:10]):
        aged.predict(i, instance)
    assert aged.pending == 4 and not aged.label(5, 0) and aged.label(6, 0)
    with pytest.raises(ValueError):
        DelayedLabels(Spy(), s.get_schema(), max_pending=0)


def test_delayed_labels_with_timestamps():
    from datetime import datetime, timedelta

    s = stream(50)
    instances = list(s)
    session = DelayedLabels(Spy(), s.get_schema(), max_delay=10.0)
    for i in range(5):
        session.predict(i, instances[i], timestamp=float(i))       # predicted at 0, 1, 2, 3, 4
    assert session.label(0, 1, timestamp=6.0) and session.label(3, 1, timestamp=7.0) and session.mean_delay == 5.0
    assert session.label(1, 1, timestamp=11.0), "exactly max_delay late still counts"
    session.predict(5, instances[5], timestamp=13.5)                # 13.5 - 2 > 10: observation 2 is dropped
    assert session.expired == 1 and session.pending == 2 and not session.label(2, 1, timestamp=13.6)
    assert not session.label(4, 1, timestamp=14.5) and session.expired == 2, "its own label came too late"
    assert session.labelled == 3 and session.evaluator.instances_seen == 3 and session.pending == 1
    with pytest.raises(ValueError, match="needs a timestamp"):
        session.predict(6, instances[6])

    dated = DelayedLabels(Spy(), s.get_schema(), max_delay=timedelta(hours=1))
    start = datetime(2026, 1, 1)
    dated.predict("a", instances[0], timestamp=start)
    dated.predict("b", instances[1], timestamp=start + timedelta(minutes=50))
    assert dated.label("b", 0, timestamp=start + timedelta(minutes=70)) and not dated.label("a", 0, timestamp=start + timedelta(minutes=70))
    assert dated.mean_delay == timedelta(minutes=20)
    free = DelayedLabels(Spy(), s.get_schema())                     # timestamps without a limit: only measured
    free.predict(0, instances[0], timestamp=2.0)
    assert free.label(0, 1, timestamp=9.0) and free.mean_delay == 7.0 and free.expired == 0


def test_delayed_labels_regression():
    X = np.arange(8.0).reshape(4, 2)
    s = NumpyStream(X, np.array([1.0, 2.0, 3.0, 4.0]), target_type="numeric")

    class Constant(Spy):
        def predict(self, instance):
            return 2.0

    session = DelayedLabels(Constant(), s.get_schema())
    for i, instance in enumerate(s):
        session.predict(i, instance)
    for i in (3, 1):
        assert session.label(i, [1.0, 2.0, 3.0, 4.0][i])
    assert session.evaluator.mae() == 1.0  # |2-4| and |2-2|
