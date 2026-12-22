"""Phase D: metrics of probabilities, multi-label selection, unknown and partial labels, adaptive intervals."""
import pickle

import numpy as np
import pytest

from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.core import Instance, MultiLabelInstance, RegressionInstance
from fugaxml.evaluation import (ClassificationEvaluator, DelayedLabels, MultiLabelEvaluator, ProbabilisticEvaluator,
                                ProbabilisticWindowedEvaluator)
from fugaxml.foundation.automl import FoundationAutoML
from fugaxml.multilabel import BinaryRelevance, ClassifierChain, OnlineThresholds
from fugaxml.regressor import AdaptiveInterval, FIMTDD, TargetMean
from fugaxml.stream import MultiLabelSchema, Schema

sklearn = pytest.importorskip("sklearn.metrics")


def scored(n=4000, seed=0, grid=None):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    p = np.clip(0.15 + 0.35 * y + rng.normal(0, 0.2, n), 0, 1)
    return y, (np.floor(p * grid) / grid if grid else p)


def test_probabilities_against_scikit_learn():
    y, p = scored(grid=1000)  # on the grid the fixed-memory areas are exact
    evaluator = ProbabilisticEvaluator(bins=1000)
    for label, proba in zip(y, p):
        evaluator.update(label, proba)
    assert evaluator.roc_auc() == pytest.approx(sklearn.roc_auc_score(y, p), abs=1e-12)
    assert evaluator.pr_auc() == pytest.approx(sklearn.average_precision_score(y, p), abs=1e-12)
    assert evaluator.brier() == pytest.approx(sklearn.brier_score_loss(y, p), abs=1e-12)
    assert evaluator.log_loss() == pytest.approx(sklearn.log_loss(y, np.clip(p, 1e-15, 1 - 1e-15)), abs=1e-9)
    table = evaluator.calibration()
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum((bins == b).mean() * abs(p[bins == b].mean() - y[bins == b].mean()) for b in np.unique(bins))
    assert evaluator.ece() == pytest.approx(ece, abs=1e-12) and table["instances"].sum() == len(y)


def test_grid_error_is_small_and_window_is_exact():
    y, p = scored()
    coarse, window = ProbabilisticEvaluator(bins=1000), ProbabilisticWindowedEvaluator(window_size=500)
    for label, proba in zip(y, p):
        coarse.update(label, proba)
        window.update(label, proba)
    assert abs(coarse.roc_auc() - sklearn.roc_auc_score(y, p)) < 1e-3
    assert abs(coarse.pr_auc() - sklearn.average_precision_score(y, p)) < 1e-3
    assert window.roc_auc() == pytest.approx(sklearn.roc_auc_score(y[-500:], p[-500:]), abs=1e-12)
    assert window.pr_auc() == pytest.approx(sklearn.average_precision_score(y[-500:], p[-500:]), abs=1e-12)
    assert len(window.result_windows) == 8 and window.metrics_per_window()["instances"].iloc[-1] == 4000
    restored = pickle.loads(pickle.dumps(window))
    assert restored.metrics() == window.metrics()


def test_vectors_unanswered_and_the_auc_of_classes_is_another_number():
    y, p = scored(800)
    soft, hard = ProbabilisticEvaluator(), ClassificationEvaluator(schema=Schema(["a"], ["0", "1"]))
    for label, proba in zip(y, p):
        soft.update(label, np.array([2 * (1 - proba), 2 * proba]))  # not normalised
        hard.update(int(label), int(proba >= 0.5))
    assert soft.roc_auc() == pytest.approx(sklearn.roc_auc_score(y, np.floor(p * 1000) / 1000), abs=1e-9)
    assert hard.roc_auc() == pytest.approx(sklearn.roc_auc_score(y, (p >= 0.5).astype(int)), abs=1e-9)
    assert soft.roc_auc() > hard.roc_auc()  # one threshold is one point of the curve
    empty = ProbabilisticEvaluator()
    empty.update(1, None)
    empty.update(0, np.zeros(2))
    assert (empty.unanswered, empty.brier()) == (2, 0.25)
    with pytest.raises(ValueError):
        empty.update(1, 1.5)
    with pytest.raises(ValueError):
        ProbabilisticWindowedEvaluator()


LABELS = MultiLabelSchema(["a", "b"], ["bearing", "overheat", "leak"])


def machine(i, rng):
    x = rng.normal(size=2)
    return x, np.array([x[0] > 0.3, x[1] > 0.5, x[0] + x[1] > 1.6]).astype(np.int64)


def test_unknown_labels_are_not_counted_and_not_learned():
    evaluator = MultiLabelEvaluator(schema=LABELS)
    evaluator.update(np.array([1, -1, 0]), np.array([1, 1, 1]))
    evaluator.update(np.array([-1, -1, -1]), np.array([1, 1, 1]))  # nothing known: not an instance
    assert evaluator.hamming_loss() == 50.0 and evaluator._n == 1
    rng = np.random.default_rng(0)
    masked, full = BinaryRelevance(LABELS, NaiveBayes), BinaryRelevance(LABELS, NaiveBayes)
    for i in range(400):
        x, y = machine(i, rng)
        full.train(MultiLabelInstance(LABELS, x, np.array([y[0], y[1], 0])))  # the third label never positive here
        masked.train(MultiLabelInstance(LABELS, x, np.array([y[0], y[1], -1])))
    probe = Instance.from_array(LABELS, [1.0, 1.0])
    assert np.allclose(masked.predict_proba(probe)[:2], full.predict_proba(probe)[:2])  # the known labels learn the same
    assert masked.predict_proba(probe)[2] == 0.0  # its classifier was never trained
    assert masked.accepts_unknown_labels and not ClassifierChain(LABELS, NaiveBayes).accepts_unknown_labels
    with pytest.raises(ValueError):
        ClassifierChain(LABELS, NaiveBayes).train(MultiLabelInstance(LABELS, np.zeros(2), np.array([1, -1, 0])))


def test_labels_of_one_observation_arriving_at_different_times():
    rng = np.random.default_rng(1)
    stream = [machine(i, rng) for i in range(600)]

    def run(partial):
        session = DelayedLabels(OnlineThresholds(BinaryRelevance(LABELS, lambda s: HoeffdingTree(s, grace_period=30))), LABELS, max_pending=1000)
        completed = []
        for i, (x, y) in enumerate(stream):
            session.predict(i, Instance.from_array(LABELS, x))
            if i >= 5:  # the first failure type is confirmed 5 events later, the others 40 later
                first = stream[i - 5][1]
                completed.append(session.label(i - 5, np.array([first[0], -1, -1]) if partial else first))
            if partial and i >= 40:
                rest = stream[i - 40][1]
                completed.append(session.label(i - 40, np.array([-1, rest[1], rest[2]])))
        return session, completed

    session, completed = run(True)
    assert session.labelled == 560 and session.partial_labels == 595 and session.pending == 40
    assert completed.count(True) == 560
    assert session.evaluator._n == 595 + 560  # every delivery with something known is scored once
    assert session.label(0, np.array([1, 1, 1])) is False and session.unknown == 1  # complete: no longer waiting
    assert session.label(599, np.array([-1, -1, -1])) is False and session.label(598, stream[598][1][:1].tolist() + [-1, -1]) is False
    before = session.evaluator._n
    assert session.label(598, np.array([1 - stream[598][1][0], -1, -1])) is False  # given already: not counted again
    assert session.evaluator._n == before and session.duplicate_labels == 2
    whole, _ = run(False)
    # per label, the counts are those of labelling everything at once for the label that came at the same time
    assert whole.labelled == 595
    restored = pickle.loads(pickle.dumps(session))
    assert restored.label(590, np.array([-1, 0, 0])) is True and restored.labelled == 561
    with pytest.raises(ValueError):  # a chain cannot learn part of a target
        DelayedLabels(ClassifierChain(LABELS, NaiveBayes), LABELS).label("k", np.array([1, -1, 0]))


def test_partial_label_held_before_its_observation_and_expiry():
    session = DelayedLabels(BinaryRelevance(LABELS, NaiveBayes), LABELS, max_pending=2, hold_labels=5)
    assert session.label("a", np.array([1, -1, -1])) is False and session.label("a", np.array([-1, 0, -1])) is False
    session.predict("a", Instance.from_array(LABELS, [0.0, 0.0]))  # both parts are applied; the third is still unknown
    assert (session.pending, session.partial_labels, session.labelled, session.duplicate_labels) == (1, 1, 0, 0)
    session.predict("b", Instance.from_array(LABELS, [0.0, 0.0]))
    session.predict("c", Instance.from_array(LABELS, [0.0, 0.0]))  # "a" expires partially labelled
    assert session.expired == 1 and session.label("a", np.array([-1, -1, 1])) is False


def cost(y_true, y_pred):
    known = y_true >= 0
    return float((5.0 * ((y_true == 1) & (y_pred == 0)) + 1.0 * ((y_true == 0) & (y_pred == 1)))[known].sum())


class Constant:
    def __init__(self, schema, value):
        self.value = np.array(value)

    def predict(self, instance):
        return self.value

    def train(self, instance):
        pass


def select(metric, n=120):
    # label 0 is rare (1 in 10) and label 1 always present: "never" misses every rare failure, "always" raises nine false alarms in ten
    schema = MultiLabelSchema(["a"], ["rare", "common"])
    candidates = {"never": lambda: Constant(schema, [0, 1]), "always": lambda: Constant(schema, [1, 1])}
    automl = FoundationAutoML(schema, candidates, grace_period=100, warm_start=0, metric=metric)
    for i in range(n):
        instance = MultiLabelInstance(schema, np.zeros(1), np.array([int(i % 10 == 0), 1]))
        automl.predict(instance)
        automl.train(instance)
    return automl


def test_multilabel_selection_by_hamming_macro_f1_or_cost(tmp_path):
    assert select(None).incumbent == "never"  # Hamming loss 0.05 against 0.45
    by_f1 = select("macro_f1")
    assert by_f1.incumbent == "always"  # F1 of the rare label 0 against 0.18
    assert by_f1.history[0]["score"] == pytest.approx(0.5) and by_f1.history[1]["score"] == pytest.approx((1 + 2 * 10 / 110) / 2)
    assert select(cost).incumbent == "never"  # 10 misses at 5 against 90 false alarms at 1
    assert select(lambda y, p: 20.0 * ((y == 1) & (p == 0)).sum() + ((y == 0) & (p == 1)).sum()).incumbent == "always"
    half = select("macro_f1", n=50)  # stopped in the middle of the comparison
    half.save_checkpoint(tmp_path)
    schema = half.schema
    candidates = {"never": lambda: Constant(schema, [0, 1]), "always": lambda: Constant(schema, [1, 1])}
    restored = FoundationAutoML.from_checkpoint(tmp_path, candidates)
    for i in range(50, 120):
        instance = MultiLabelInstance(schema, np.zeros(1), np.array([int(i % 10 == 0), 1]))
        restored.predict(instance)
        restored.train(instance)
    assert restored.incumbent == "always" and [h["score"] for h in restored.history] == [h["score"] for h in by_f1.history]
    with pytest.raises(ValueError):
        FoundationAutoML(Schema(["a"], ["0", "1"]), {"nb": NaiveBayes}, metric="macro_f1")
    with pytest.raises(ValueError):
        FoundationAutoML(schema, candidates, metric="f2")


def regression_schema():
    from fugaxml.stream import NumpyStream

    return NumpyStream(np.zeros((2, 1)), np.zeros(2), target_type="numeric").get_schema()


def test_interval_width_is_the_conformal_quantile_and_adapts():
    schema = regression_schema()
    rng = np.random.default_rng(0)
    fixed = AdaptiveInterval(TargetMean(schema), coverage=0.9, window=200, gamma=0.0)
    assert fixed.predict_interval(Instance.from_array(schema, [0.0])) == (-np.inf, np.inf)
    errors = []
    for _ in range(300):
        instance = RegressionInstance(schema, np.zeros(1), float(rng.normal()))
        errors.append(abs(instance.y_value - (fixed.predict(instance) or 0.0)))
        fixed.train(instance)
    recent = np.sort(errors[-200:])
    assert fixed.half_width == recent[int(np.ceil(201 * 0.9)) - 1]
    low, high = fixed.predict_interval(Instance.from_array(schema, [0.0]))
    assert high - low == pytest.approx(2 * fixed.half_width)

    def run(gamma):
        model, rng, hits = AdaptiveInterval(TargetMean(schema), coverage=0.9, window=2000, gamma=gamma), np.random.default_rng(1), []
        for i in range(6000):
            y = float(rng.normal(0, 1 if i < 3000 else 4))  # the noise grows fourfold half way
            instance = RegressionInstance(schema, np.zeros(1), y)
            low, high = model.predict_interval(instance)
            hits.append(low <= y <= high)
            model.train(instance)
        assert model.coverage_seen == pytest.approx(np.mean(hits)) and model.intervals == 6000
        return np.mean(hits[3000:3500]), np.mean(hits)

    after_fixed, _ = run(0.0)
    after_adaptive, overall = run(0.02)
    assert after_adaptive > after_fixed + 0.1  # right after the change the fixed quantile still answers for the old noise
    assert abs(overall - 0.9) < 0.01  # the long-run coverage that the adaptation is for
    with pytest.raises(ValueError):
        AdaptiveInterval(TargetMean(schema), coverage=1.0)


def test_interval_with_late_labels_scores_the_interval_given_then():
    schema = regression_schema()
    session = DelayedLabels(AdaptiveInterval(FIMTDD(schema), coverage=0.8, window=100), schema, max_pending=100)
    rng = np.random.default_rng(2)
    xs = rng.normal(size=(500, 1))
    for i, x in enumerate(xs):
        session.predict(i, Instance.from_array(schema, x))
        if i >= 20:
            session.label(i - 20, float(3 * xs[i - 20, 0] + rng.normal(0, 0.5)))
    model = session.learner
    assert model.intervals == 480 and 0.7 < model.coverage_seen < 0.9 and np.isfinite(model.mean_width)
    copy = pickle.loads(pickle.dumps(model))
    assert copy.half_width == model.half_width and copy.coverage_seen == model.coverage_seen
