"""What runs in the Rust core gives the same answers as the Python loop it replaced."""
import pickle

import numpy as np
import pytest

from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.evaluation import MultiLabelEvaluator, RegressionEvaluator, RegressionWindowedEvaluator, prequential_evaluation
from fugaxml.multilabel import BinaryRelevance, ClassifierChain, EnsembleOfChains, multilabel_stream_from_file
from fugaxml.regressor import FIMTDD, TargetMean
from fugaxml.stream import MultiLabelNumpyStream, NumpyStream


def multilabel(n=400):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 6))
    Y = np.stack([X[:, 0] > 0, X[:, 1] + X[:, 2] > 0, (X[:, 0] > 0) ^ (X[:, 3] > 0), X[:, 4] > 1.5], axis=1).astype(int)
    return X, Y


def in_python(learner):
    for chain in [learner, *getattr(learner, "chains", [])]:
        chain._native = None
    return learner


@pytest.mark.parametrize("base", [NaiveBayes, HoeffdingTree])
@pytest.mark.parametrize("build", [lambda s, b: BinaryRelevance(s, b), lambda s, b: ClassifierChain(s, b, seed=3), lambda s, b: EnsembleOfChains(s, b, 4)])
def test_label_loop_in_rust_equals_the_python_loop(base, build):
    X, Y = multilabel()
    schema = MultiLabelNumpyStream(X, Y).get_schema()
    fast, slow = build(schema, base), in_python(build(schema, base))
    assert all(chain._native is not None for chain in [fast, *getattr(fast, "chains", [])])
    for a, b in zip(MultiLabelNumpyStream(X, Y), MultiLabelNumpyStream(X, Y)):
        assert np.array_equal(fast.predict_proba(a), slow.predict_proba(b)), "probabilities are the same numbers, not close ones"
        fast.train(a)
        slow.train(b)
    spaced = MultiLabelNumpyStream(X, np.asfortranarray(Y))  # rows of labels that are not contiguous in memory
    fast.train(next(iter(spaced)))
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


@pytest.mark.parametrize("batch", [1, 7, 64])
@pytest.mark.parametrize("base", [TargetMean, FIMTDD])
def test_regression_blocks_in_rust_equal_the_python_loop(base, batch):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(1500, 5))
    y = 2 * X[:, 0] + X[:, 1] * X[:, 2]

    def run(optimise):
        stream = NumpyStream(X, y, target_type="numeric")
        return prequential_evaluation(stream, base(stream.get_schema()), batch_size=batch, window_size=200, store_predictions=True, optimise=optimise)

    fast, slow = run(True), run(False)
    assert np.array_equal(fast.predictions(), slow.predictions()) and fast.cumulative.metrics() == slow.cumulative.metrics()
    assert fast.windowed.rmse() == slow.windowed.rmse()


def test_csv_table_reader(tmp_path):
    (tmp_path / "toy.csv").write_text("'a', b ,rain,wind\n1.5,-2e3,1,0\n\n# a comment\n 0.1 ,7,0,1\n")
    stream = multilabel_stream_from_file(tmp_path / "toy.csv", labels=2)
    rows = list(stream)
    assert list(stream.get_schema().feature_names) == ["a", "b"] and list(stream.get_schema().label_names) == ["rain", "wind"]
    assert [r.x.tolist() for r in rows] == [[1.5, -2000.0], [0.1, 7.0]] and [r.y_labels.tolist() for r in rows] == [[1, 0], [0, 1]]
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n3\n")
    with pytest.raises(ValueError, match="1 values for 2 columns"):
        multilabel_stream_from_file(tmp_path / "bad.csv", labels=1)
    (tmp_path / "text.csv").write_text("a,b\n1,yes\n")
    with pytest.raises(ValueError, match="bad number"):
        multilabel_stream_from_file(tmp_path / "text.csv", labels=1)


def sums_in_python(y, p, window=None):
    """The sums of the regression metrics as the Python evaluators kept them before the core did."""
    total = dict(abs=0.0, sq=0.0, abs_t=0.0, sq_t=0.0, sum=0.0, n=0)
    buffer, rows = [], []

    def add(y, p, mean, sign=1.0):
        total["abs"] += sign * abs(y - p)
        total["sq"] += sign * (y - p) ** 2
        total["abs_t"] += sign * abs(mean - y)
        total["sq_t"] += sign * (mean - y) ** 2
        total["sum"] += sign * y
        total["n"] += int(sign)

    for count, (yi, pi) in enumerate(zip(y.tolist(), p.tolist()), 1):
        if window is None:
            add(yi, pi, total["sum"] / total["n"] if total["n"] else 0.0)
        else:
            mean = total["sum"] / min(len(buffer) + 1, window)
            if len(buffer) == window:
                add(*buffer.pop(0), sign=-1.0)
            buffer.append((yi, pi, mean))
            add(yi, pi, mean)
        rows.append(tuple(total.values()))
    return rows


@pytest.mark.parametrize("kind, window", [(RegressionEvaluator, None), (RegressionEvaluator, 64), (RegressionWindowedEvaluator, 64)])
def test_regression_sums_in_rust_are_the_python_sums_bit_for_bit(kind, window):
    rng = np.random.default_rng(3)
    y = rng.normal(size=1000) * np.exp(rng.normal(0, 4, 1000))  # many magnitudes, to exercise the rounding
    p = y + rng.normal(size=1000)
    expected = sums_in_python(y, p, window if kind is RegressionWindowedEvaluator else None)
    one, many = kind(window_size=window), kind(window_size=window)
    for i in range(len(y)):
        one.update(y[i], p[i])
        assert (one._abs, one._sq, one._abs_t, one._sq_t, one._sum, one.instances_seen) == expected[i]
    many.update_many(y[:333], p[:333])
    many.update_many(y[333:], p[333:])
    assert many._sums.state == one._sums.state and many.result_windows == one.result_windows and many.metrics() == one.metrics()
    assert len(one.result_windows) == (1000 // window if window else 0) and one.get_instances_seen() == 1000
    again = pickle.loads(pickle.dumps(one))
    again.update(1.0, 2.0)
    one.update(1.0, 2.0)
    assert again.metrics() == one.metrics() and again.result_windows == one.result_windows
    with pytest.raises(ValueError, match="Invalid ground-truth"):
        one.update_many(np.array([1.0, np.nan]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="Invalid ground-truth"):
        one.update(float("inf"), 1.0)


def test_multilabel_evaluator_pickles():
    evaluator = MultiLabelEvaluator()
    evaluator.update([1, 0, 1], [1, 1, 0])
    again = pickle.loads(pickle.dumps(evaluator))
    again.update([0, 1, 1], [0, 1, 1])
    evaluator.update([0, 1, 1], [0, 1, 1])
    assert again.metrics() == evaluator.metrics()
