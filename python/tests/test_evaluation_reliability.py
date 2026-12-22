"""Evaluation gives the same answer whichever way it runs, and what is scored
with a late label is the prediction made at the time."""
import numpy as np
import pytest

from fugaxml import _context
from fugaxml.anomaly import HalfSpaceTrees
from fugaxml.classifier import HoeffdingTree, MajorityClass, NaiveBayes
from fugaxml.core import Instance, MultiLabelInstance
from fugaxml.evaluation import (AnomalyDetectionEvaluator, AnomalyDetectionWindowedEvaluator, DelayedLabels, _native_loop,
                                prequential_evaluation, prequential_evaluation_anomaly)
from fugaxml.foundation import FoundationAutoML
from fugaxml.multilabel import BinaryRelevance, OnlineThresholds
from fugaxml.regressor import FIMTDD, Regressor
from fugaxml.stream import MultiLabelNumpyStream, MultiLabelSchema, NumpyStream, Schema
from fugaxml.classifier import Classifier


# -- A1: the loop in the Rust core is used only when it gives what the Python methods give ----------
class AlwaysOne(HoeffdingTree):
    def predict(self, instance):
        return 1


class NeverLearns(HoeffdingTree):
    def train(self, instance):
        pass


class AlwaysSeven(FIMTDD):
    def predict(self, instance):
        return 7.0


def mostly_zero():
    return NumpyStream(np.ones((100, 1)), np.array([0] * 99 + [1]))


@pytest.mark.parametrize("batch_size", [1, 10])
def test_a_redefined_method_is_used_by_both_routes(batch_size):
    accuracy = {optimise: prequential_evaluation(mostly_zero(), AlwaysOne(mostly_zero().get_schema()), optimise=optimise, batch_size=batch_size)
                .cumulative.accuracy() for optimise in (False, True)}
    assert accuracy[False] == accuracy[True] == 1.0

    # only `train` redefined: the tree never learns, so it never predicts a class and every instance is wrong
    X = np.random.default_rng(0).normal(size=(300, 2))
    stream = NumpyStream(X, (X[:, 0] > 0).astype(int))
    results = [prequential_evaluation(stream, NeverLearns(stream.get_schema()), optimise=optimise, batch_size=batch_size, store_predictions=True)
               for optimise in (False, True)]
    assert results[0].cumulative.accuracy() == results[1].cumulative.accuracy()
    learned = prequential_evaluation(stream, HoeffdingTree(stream.get_schema()), batch_size=batch_size).cumulative.accuracy()
    assert learned > results[0].cumulative.accuracy() + 20, "a tree that learns does much better than one whose train does nothing"

    y = X[:, 0] * 3
    regression = NumpyStream(X, y, target_type="numeric")
    mae = [prequential_evaluation(regression, AlwaysSeven(regression.get_schema()), optimise=optimise, batch_size=batch_size).cumulative.mae()
           for optimise in (False, True)]
    assert mae[0] == mae[1] == pytest.approx(np.abs(y - 7.0).mean())


def test_a_method_set_on_the_object_and_an_anomaly_detector():
    schema = mostly_zero().get_schema()
    tree = HoeffdingTree(schema)
    assert _native_loop(tree, Classifier, ("train", "predict"))
    tree.predict = lambda instance: 1
    assert not _native_loop(tree, Classifier, ("train", "predict"))
    assert prequential_evaluation(mostly_zero(), tree).cumulative.accuracy() == 1.0

    class Flat(HalfSpaceTrees):
        def score_instance(self, instance):
            return 0.5

    X = np.random.default_rng(1).normal(size=(400, 2))
    stream = NumpyStream(X, (np.abs(X[:, 0]) > 2).astype(int))
    flat = [prequential_evaluation_anomaly(stream, Flat(stream.get_schema()), optimise=optimise).cumulative.auc() for optimise in (False, True)]
    assert flat[0] == flat[1] == 0.5


def test_the_library_learners_keep_the_fast_route():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20_000, 5))
    stream = NumpyStream(X, (X[:, 0] + X[:, 1] > 0).astype(int))
    assert _native_loop(HoeffdingTree(stream.get_schema()), Classifier, ("train", "predict"), 1)
    assert _native_loop(FIMTDD(NumpyStream(X, X[:, 0], target_type="numeric").get_schema()), Regressor, ("train", "predict"), 16)
    fast = prequential_evaluation(stream, HoeffdingTree(stream.get_schema()), optimise=True)
    slow = prequential_evaluation(stream, HoeffdingTree(stream.get_schema()), optimise=False)
    assert fast.cumulative.accuracy() == slow.cumulative.accuracy()
    assert fast.wallclock() < slow.wallclock() / 3, (fast.wallclock(), slow.wallclock())


# -- A2: a label is checked before the observation is consumed ---------------------------------------
class Counting:
    """Predicts 0 and counts what it is trained on."""

    def __init__(self):
        self.trained = []

    def predict(self, instance):
        return 0

    def train(self, instance):
        self.trained.append(instance)


def waiting(schema, learner=None):
    session = DelayedLabels(learner or Counting(), schema)
    session.predict("a", Instance.from_array(schema, [1.0]))
    return session


@pytest.mark.parametrize("bad", [2, -1, 0.9, float("nan"), "1", None, True, [1]])
def test_an_invalid_class_changes_nothing_and_can_be_corrected(bad):
    session = waiting(Schema(["v"], ["ok", "fail"]))
    with pytest.raises((ValueError, TypeError)):
        session.label("a", bad)
    assert session.pending == 1 and session.labelled == 0 and session.unknown == 0 and session.evaluator.get_instances_seen() == 0
    assert not session.learner.trained
    assert session.label("a", 1)
    assert len(session.learner.trained) == 1 and session.learner.trained[0].y_index == 1 and session.evaluator.get_instances_seen() == 1
    assert not session.label("a", 1) and len(session.learner.trained) == 1, "trained once"


def test_whole_numbers_in_other_types_are_class_indices():
    for good in (1, np.int64(1), 1.0, np.float32(1.0)):
        session = waiting(Schema(["v"], ["ok", "fail"]))
        assert session.label("a", good) and session.learner.trained[0].y_index == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), "3", None, [1.0], True])
def test_an_invalid_regression_target_changes_nothing(bad):
    session = waiting(Schema(["v"], None))
    with pytest.raises((ValueError, TypeError)):
        session.label("a", bad)
    assert session.pending == 1 and session.evaluator.get_instances_seen() == 0 and not session.learner.trained
    assert session.label("a", np.float32(2.5)) and session.learner.trained[0].y_value == 2.5


@pytest.mark.parametrize("bad", [[1], [1, 0, 1], [0, 2], [0.5, 1], [float("nan"), 0], [[0, 1]], 1, None])
def test_an_invalid_multilabel_target_changes_nothing(bad):
    schema = MultiLabelSchema(["v"], ["x", "y"])

    class Zeros(Counting):
        def predict(self, instance):
            return np.zeros(2, dtype=np.int64)

    session = waiting(schema, Zeros())
    with pytest.raises((ValueError, TypeError)):
        session.label("a", bad)
    assert session.pending == 1 and session.evaluator.get_instances_seen() == 0 and not session.learner.trained
    assert session.label("a", [0, 1]) and list(session.learner.trained[0].y_labels) == [0, 1]


def test_an_error_while_training_is_passed_on_and_the_observation_is_not_scored_twice():
    class Breaks(Counting):
        def train(self, instance):
            raise RuntimeError("half trained")

    session = waiting(Schema(["v"], ["ok", "fail"]), Breaks())
    with pytest.raises(RuntimeError, match="half trained"):
        session.label("a", 1)
    assert session.train_errors == 1 and session.labelled == 1 and session.pending == 0 and session.evaluator.get_instances_seen() == 1
    assert not session.label("a", 1) and session.evaluator.get_instances_seen() == 1


# -- A3: thresholds count the probabilities given at the time ----------------------------------------
def quarter(classifier):
    """A learner that gives 0.25 to the only label, wrapped with thresholds."""
    schema = MultiLabelSchema(["v"], ["fail"])
    base = BinaryRelevance(schema, classifier)
    for target in [0, 0, 0, 1]:
        base.train(MultiLabelInstance.from_array(schema, [1], [target]))
    return schema, base, OnlineThresholds(base, bins=100, min_positives=1)


@pytest.mark.parametrize("classifier", [HoeffdingTree, NaiveBayes, MajorityClass])
@pytest.mark.parametrize("order", [("b", "a"), ("a", "b")])
def test_delayed_thresholds_use_the_original_probabilities(classifier, order):
    schema, base, model = quarter(classifier)
    session = DelayedLabels(model, schema)
    for key in ("a", "b"):  # the same values, two events
        x = Instance.from_array(schema, [1])
        np.testing.assert_allclose(base.predict_proba(x), [0.25])
        session.predict(key, x)
    labels = {"a": [1], "b": [0]}
    for key in order:
        assert session.label(key, labels[key])
    # Both were given 0.25: every threshold up to 0.25 has the same F1, and the one nearest to 0.5 is kept.
    assert float(model.thresholds[0]) == pytest.approx(0.25)


def test_each_event_keeps_its_own_context_and_an_expired_one_is_dropped():
    schema, base, model = quarter(NaiveBayes)
    seen = []
    original = model._native.update
    model._native = type("Spy", (), {"update": lambda self, proba, y: (seen.append((float(proba[0]), int(y[0]))), original(proba, y))[1],
                                     "predict": model._native.predict, "thresholds": property(lambda self: model_thresholds())})()
    model_thresholds = lambda: None  # noqa: E731  (not read in this test)
    session = DelayedLabels(model, schema, max_pending=2)
    x = Instance.from_array(schema, [1])
    session.predict("a", x)                                         # given 0.25
    session.predict("b", x)                                         # the same object, another event: 0.25 too
    assert session.label("b", [1])                                  # the learner now gives 2/5
    session.predict("c", x)
    session.predict("d", x)                                         # "a" is the oldest of three: dropped, with its context
    assert session.expired == 1 and session.pending == 2 and not session.label("a", [0])
    assert session.label("c", [0])
    assert seen == [(0.25, 1), (pytest.approx(0.4), 0)], "b with the probability given when it was predicted, then c with its own"


def test_thresholds_in_blocks_count_what_was_given_before_the_block_was_learned():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3))
    Y = np.stack([X[:, 0] > 0, X[:, 1] > 1.2], axis=1).astype(int)
    stream = MultiLabelNumpyStream(X, Y)
    schema = stream.get_schema()

    def by_hand(batch_size):
        base = BinaryRelevance(schema, NaiveBayes)
        model = OnlineThresholds(BinaryRelevance(schema, NaiveBayes))
        instances, thresholds = list(MultiLabelNumpyStream(X, Y)), None
        reference = OnlineThresholds(base)
        for start in range(0, len(instances), batch_size):
            block = instances[start:start + batch_size]
            given = [np.array(base.predict_proba(i), dtype=np.float64) for i in block]     # all before any is learned
            for instance, proba in zip(block, given):
                reference._native.update(proba, np.ascontiguousarray(instance.y_labels, dtype=np.int64))
                base.train(instance)
        prequential_evaluation(MultiLabelNumpyStream(X, Y), model, batch_size=batch_size)
        return model.thresholds, reference.thresholds

    for batch_size in (1, 7, 64):                                    # 600 is not a multiple of 7 or 64: the last block is shorter
        evaluated, expected = by_hand(batch_size)
        np.testing.assert_allclose(evaluated, expected, err_msg=f"blocks of {batch_size}")


# -- A4: candidates are compared on what each predicted at the time ----------------------------------
class Zero:
    def predict(self, instance):
        return 0

    def train(self, instance):
        pass


class Latest(Zero):
    """Predicts the last label it was trained on: it looks perfect if it is scored after learning."""
    last = 0

    def predict(self, instance):
        return self.last

    def train(self, instance):
        self.last = instance.y_index


class One(Zero):
    def predict(self, instance):
        return 1


def test_automl_compares_only_predictions_made_before_the_feedback():
    schema = Schema(["v"], ["ok", "fail"])
    selector = FoundationAutoML(schema, {"zero": Zero, "latest": Latest}, grace_period=2, warm_start=0)
    session = DelayedLabels(selector, schema)
    for key in (1, 2):
        assert session.predict(key, Instance.from_array(schema, [key])) == 0
    for key in (2, 1):
        assert session.label(key, 1)
    # Both predicted 0 twice before any label: a tie at zero, and a tie keeps the incumbent.
    assert selector.incumbent == "zero" and [h["score"] for h in selector.history] == [0.0, 0.0], selector.history


def test_a_new_candidate_gets_no_credit_for_what_its_predecessor_predicted():
    schema = Schema(["v"], ["ok", "fail"])
    selector = FoundationAutoML(schema, {"zero": Zero, "one": One, "other": One}, grace_period=2, warm_start=0)
    session = DelayedLabels(selector, schema)
    for key in range(4):                                             # four predictions while "one" is the challenger
        session.predict(key, Instance.from_array(schema, [key]))
    assert session.label(0, 1) and session.label(1, 1)               # "one" was right twice: it replaces "zero"
    assert selector.incumbent == "one" and selector.history[2]["candidate"] == "other" and selector.history[2]["outcome"] == "being compared"
    other = selector._challenger
    assert session.label(2, 1) and session.label(3, 1)               # predicted before "other" existed
    assert other["n"] == 0 and other["sum"] == 0.0 and other["entry"]["instances"] == 2, "it learned from them and was not scored"
    assert selector._incumbent["n"] == 0, "neither was the incumbent: a comparison is over the same instances for both"
    for key in (10, 11):                                             # two observations of the new comparison
        session.predict(key, Instance.from_array(schema, [key]))
    for key in (11, 10):
        assert session.label(key, 0)
    assert selector.incumbent == "one" and selector.history[2]["outcome"] == "lost" and selector.history[2]["score"] == 0.0
    assert selector.telemetry["instances"] == 6


def test_automl_without_a_context_scores_what_is_predicted_at_that_moment():
    schema = Schema(["v"], ["ok", "fail"])
    selector = FoundationAutoML(schema, {"zero": Zero, "one": One}, grace_period=3, warm_start=0)
    stream = NumpyStream(np.arange(6.0)[:, None], np.array([1, 1, 1, 1, 1, 0]))
    for instance in stream:                                          # a plain loop: predict, then train
        selector.predict(instance)
        selector.train(instance)
    assert selector.incumbent == "one" and selector.telemetry["switches"] == 1
    for batch_size in (1, 4):                                        # and through the evaluation loop, in blocks too
        again = FoundationAutoML(schema, {"zero": Zero, "latest": Latest}, grace_period=4, warm_start=0)
        prequential_evaluation(stream, again, batch_size=batch_size)
        expected = "latest" if batch_size == 1 else "zero"           # in one block of 4 both predicted 0 before any label
        assert again.incumbent == expected, (batch_size, again.history)


def test_automl_hands_each_candidate_its_own_prediction_and_context():
    seen = {}

    class Remembers(Zero):
        def __init__(self, name):
            self.name = name

        def predict_with_context(self, instance):
            return 0, (self.name, float(instance.x[0]))

        def train(self, instance, prediction=None, context=None):
            seen.setdefault(self.name, []).append((prediction, context, float(instance.x[0])))

    schema = Schema(["v"], ["ok", "fail"])
    selector = FoundationAutoML(schema, {"a": lambda: Remembers("a"), "b": lambda: Remembers("b")}, grace_period=10, warm_start=0)
    session = DelayedLabels(selector, schema)
    for key in (1.0, 2.0):
        session.predict(key, Instance.from_array(schema, [key]))
    session.label(2.0, 0)
    session.label(1.0, 0)
    assert seen == {"a": [(0, ("a", 2.0), 2.0), (0, ("a", 1.0), 1.0)], "b": [(0, ("b", 2.0), 2.0), (0, ("b", 1.0), 1.0)]}


def test_automl_checkpoint_keeps_the_identities(tmp_path):
    schema = Schema(["v"], ["ok", "fail"])
    candidates = {"zero": Zero, "one": One}
    selector = FoundationAutoML(schema, candidates, grace_period=4, warm_start=0)
    session = DelayedLabels(selector, schema)
    for key in range(4):
        session.predict(key, Instance.from_array(schema, [key]))
    session.label(0, 1)
    selector.save_checkpoint(tmp_path)
    resumed = FoundationAutoML.from_checkpoint(tmp_path, candidates)
    session.learner = resumed                                        # the session's contexts name the candidates by identity
    for key in (1, 2, 3):
        assert session.label(key, 1)
    assert resumed.incumbent == "one" and resumed._round == 1


# -- A5: the windowed anomaly evaluator keeps a window, not the stream --------------------------------
def reference_auc(labels, scores):
    """Probability that an anomaly scores above a normal instance, ties as half."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    positives, negatives = scores[labels == 1], scores[labels == 0]
    if not len(positives) or not len(negatives):
        return None
    order = np.sort(negatives)
    below = np.searchsorted(order, positives, side="left")
    ties = np.searchsorted(order, positives, side="right") - below
    return float((below + 0.5 * ties).sum() / (len(positives) * len(negatives)))


def test_the_windowed_anomaly_evaluator_keeps_only_its_window():
    schema, window = Schema(["v"], ["a", "b"]), 1000
    evaluator = AnomalyDetectionWindowedEvaluator(schema, window)
    rng = np.random.default_rng(0)
    labels = (rng.random(100_000) < 0.05).astype(int)
    scores = np.round(rng.normal(labels * 0.8, 1.0), 2)              # rounded: ties happen
    for i, (label, score) in enumerate(zip(labels, scores), start=1):
        evaluator.update(int(label), float(score))
        assert len(evaluator._scores) <= window and len(evaluator._labels) <= window
        if i % window == 0:
            expected = reference_auc(labels[i - window:i], scores[i - window:i])
            assert evaluator.result_windows[-1] == [float(i), pytest.approx(expected, abs=1e-12)]
    assert len(evaluator.result_windows) == 100 and len(evaluator._scores) == window
    assert evaluator.metrics()[1] == pytest.approx(reference_auc(labels[-window:], scores[-window:]), abs=1e-12)
    assert evaluator.auc() == [row[1] for row in evaluator.result_windows]


def test_the_history_of_windows_can_be_limited_and_the_whole_stream_auc_stays_exact():
    schema = Schema(["v"], ["a", "b"])
    rng = np.random.default_rng(1)
    labels = (rng.random(5_000) < 0.1).astype(int)
    scores = rng.normal(labels, 1.0)
    limited = AnomalyDetectionWindowedEvaluator(schema, 100, max_windows=5)
    whole = AnomalyDetectionEvaluator(schema, window_size=1000)
    for label, score in zip(labels, scores):
        limited.update(int(label), float(score))
        whole.update(int(label), float(score))
    assert len(limited.result_windows) == 5 and [row[0] for row in limited.result_windows] == [4600.0, 4700.0, 4800.0, 4900.0, 5000.0]
    assert not limited.metrics_per_window().empty if hasattr(limited.metrics_per_window(), "empty") else True
    assert whole.auc() == pytest.approx(reference_auc(labels, scores), abs=1e-12) and len(whole.result_windows) == 5
    assert whole._scores.itemsize + whole._labels.itemsize == 9, "bytes kept per instance for the exact AUC of the stream"
    with pytest.raises(ValueError):
        AnomalyDetectionWindowedEvaluator(schema, 100, max_windows=0)
    with pytest.raises(ValueError, match="Invalid ground-truth"):
        limited.update(2, 0.1)
    assert limited.get_instances_seen() == 5_000


def test_the_protocol_helpers():
    assert _context.accepts(Zero()) == frozenset() and _context.predict(Zero(), None) == (0, None)
    schema, _, model = quarter(NaiveBayes)
    assert _context.accepts(model) == {"context"}
    prediction, proba = _context.predict(model, Instance.from_array(schema, [1]))
    assert list(prediction) == [0] and list(proba) == [0.25]


def test_library_classes_that_wrap_the_native_call_keep_the_fast_route():
    from fugaxml.automl import SuccessiveHalvingClassifier

    schema = mostly_zero().get_schema()
    halving = SuccessiveHalvingClassifier(schema, base_classifiers=[HoeffdingTree(schema), NaiveBayes(schema)], budget=100)
    assert type(halving).train is not Classifier.train and _native_loop(halving, Classifier, ("train", "predict"))

    class Mine(SuccessiveHalvingClassifier):
        def train(self, instance):
            super().train(instance)

    assert not _native_loop(Mine(schema, base_classifiers=[HoeffdingTree(schema), NaiveBayes(schema)], budget=100), Classifier, ("train", "predict"))
