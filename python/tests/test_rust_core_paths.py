"""What runs in the Rust core gives the same answers as the Python loop it replaced."""
import pickle

import numpy as np
import pytest

from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.evaluation import MultiLabelEvaluator, prequential_evaluation
from fugaxml.multilabel import BinaryRelevance, ClassifierChain, EnsembleOfChains
from fugaxml.stream import MultiLabelNumpyStream, NumpyStream


def multilabel(n=400):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 6))
    Y = np.stack([X[:, 0] > 0, X[:, 1] + X[:, 2] > 0, (X[:, 0] > 0) ^ (X[:, 3] > 0), X[:, 4] > 1.5], axis=1).astype(int)
    return X, Y


def in_python(learner):
    for chain in getattr(learner, "chains", [learner]):
        chain._native = None
    return learner


@pytest.mark.parametrize("base", [NaiveBayes, HoeffdingTree])
@pytest.mark.parametrize("build", [lambda s, b: BinaryRelevance(s, b), lambda s, b: ClassifierChain(s, b, seed=3), lambda s, b: EnsembleOfChains(s, b, 4)])
def test_label_loop_in_rust_equals_the_python_loop(base, build):
    X, Y = multilabel()
    schema = MultiLabelNumpyStream(X, Y).get_schema()
    fast, slow = build(schema, base), in_python(build(schema, base))
    assert all(chain._native is not None for chain in getattr(fast, "chains", [fast]))
    for a, b in zip(MultiLabelNumpyStream(X, Y), MultiLabelNumpyStream(X, Y)):
        assert np.array_equal(fast.predict_proba(a), slow.predict_proba(b)), "probabilities are the same numbers, not close ones"
        fast.train(a)
        slow.train(b)
    again = pickle.loads(pickle.dumps(fast))
    instance = next(iter(MultiLabelNumpyStream(X, Y)))
    assert np.array_equal(again.predict_proba(instance), fast.predict_proba(instance))


def test_label_loop_checks_its_input():
    X, Y = multilabel(20)
    learner = BinaryRelevance(MultiLabelNumpyStream(X, Y).get_schema(), NaiveBayes)
    with pytest.raises(ValueError, match="0/1 vector of 4 labels"):
        learner._native.learn(X[0], np.array([0, 1, 2, 0]))
    with pytest.raises(ValueError, match="expects 6"):
        learner._native.predict_proba(X[0, :5].copy())


def test_multilabel_counts():
    evaluator = MultiLabelEvaluator()
    evaluator.update([1, 0, 1], [1, 1, 0])
    evaluator.update(np.array([0.0, 1.0, 1.0]), None)
    assert evaluator._tp.tolist() == [1, 0, 0] and evaluator._fp.tolist() == [0, 1, 0] and evaluator._fn.tolist() == [0, 1, 2]
    assert evaluator.hamming_loss() == pytest.approx(100 * (2 / 3 + 2 / 3) / 2) and evaluator.exact_match() == 0.0
    for bad in ([0, 2, 1], [0.5, 1, 0], [[0, 1, 1]]):
        with pytest.raises(ValueError, match="0/1 vectors of the same length"):
            evaluator.update(bad, [0, 1, 1])
    with pytest.raises(ValueError, match="0/1 vectors of the same length"):
        evaluator.update([0, 1, 1], [0, 1])


@pytest.mark.parametrize("batch", [1, 7, 64])
@pytest.mark.parametrize("base", [NaiveBayes, HoeffdingTree])
def test_blocks_in_rust_equal_the_python_loop(base, batch):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1500, 5))
    y = np.digitize(X[:, 0] + X[:, 1], [-0.5, 0.5])
    runs = [prequential_evaluation(NumpyStream(X, y), base(NumpyStream(X, y).get_schema()), batch_size=batch, window_size=200,
                                   store_predictions=True, optimise=optimise) for optimise in (True, False)]
    first = [0 if p is None else p for p in runs[1].predictions().tolist()]  # before any training the Python loop stores None, the core class 0
    assert runs[0].predictions().tolist() == first and runs[0].protocol == runs[1].protocol
    assert np.array_equal(runs[0].cumulative.metrics(), runs[1].cumulative.metrics(), equal_nan=True)  # a metric with no value is NaN in both
    assert runs[0].windowed.accuracy() == runs[1].windowed.accuracy()
