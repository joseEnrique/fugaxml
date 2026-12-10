"""Binary relevance, classifier chains and the multi-label file reader."""
import numpy as np
import pytest

from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.multilabel import BinaryRelevance, ClassifierChain, multilabel_stream_from_file
from fugaxml.stream import MultiLabelNumpyStream, NumpyStream


def data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    a, b = X[:, 0] > 0, X[:, 1] > 0
    return X, np.stack([a, b, a ^ b], axis=1).astype(int)  # the third label depends on the other two


def test_binary_relevance_learns_each_label_and_keeps_the_contract():
    X, Y = data()
    stream = MultiLabelNumpyStream(X, Y)
    learner = BinaryRelevance(stream.get_schema(), HoeffdingTree)
    assert learner.predict(stream.next_instance()).tolist() == [0, 0, 0]  # nothing learned: no label
    stream.restart()
    results = prequential_evaluation(stream, learner)
    f1 = results.cumulative.per_label_f1()
    assert f1[0] > 95 and f1[1] > 95, f1
    instance = MultiLabelNumpyStream(X, Y).next_instance()
    proba = learner.predict_proba(instance)
    assert proba.shape == (3,) and ((0 <= proba) & (proba <= 1)).all()
    assert learner.predict(instance).dtype == np.int64 and len(learner.learners) == 3


class Recorder:
    """A stand-in classifier: remembers what it is given and always answers class 1."""

    def __init__(self, schema):
        self.schema, self.trained, self.asked = schema, [], []

    def train(self, instance):
        self.trained.append((instance.x.tolist(), instance.y_index))

    def predict_proba(self, instance):
        self.asked.append(instance.x.tolist())
        return np.array([0.0, 1.0])


def test_a_chain_feeds_true_labels_when_training_and_predictions_when_predicting():
    X, Y = np.array([[5.0, 7.0]]), np.array([[0, 1, 0]])
    stream = MultiLabelNumpyStream(X, Y, label_names=["a", "b", "c"])
    schema, instance = stream.get_schema(), stream.next_instance()
    chain = ClassifierChain(schema, Recorder, order=[2, 0, 1])
    assert [m.schema.feature_names for m in chain.learners] == [
        ["attrib_0", "attrib_1"], ["attrib_0", "attrib_1", "label:c"], ["attrib_0", "attrib_1", "label:c", "label:a"]]
    chain.train(instance)  # true labels: c=0, a=0, b=1
    assert [m.trained[0] for m in chain.learners] == [([5.0, 7.0], 0), ([5.0, 7.0, 0.0], 0), ([5.0, 7.0, 0.0, 0.0], 1)]
    assert chain.predict(instance).tolist() == [1, 1, 1]  # every stand-in answers 1, and the next one reads that 1
    assert [m.asked[0] for m in chain.learners] == [[5.0, 7.0], [5.0, 7.0, 1.0], [5.0, 7.0, 1.0, 1.0]]

    relevance = BinaryRelevance(schema, Recorder)
    relevance.train(instance)
    assert [m.trained[0] for m in relevance.learners] == [([5.0, 7.0], 0), ([5.0, 7.0], 1), ([5.0, 7.0], 0)]


def test_chain_order_and_errors():
    X, Y = data(50)
    schema = MultiLabelNumpyStream(X, Y).get_schema()
    assert ClassifierChain(schema, NaiveBayes).order == [0, 1, 2]
    assert sorted(ClassifierChain(schema, NaiveBayes, seed=3).order) == [0, 1, 2]
    assert ClassifierChain(schema, NaiveBayes, seed=3).order == ClassifierChain(schema, NaiveBayes, seed=3).order
    with pytest.raises(ValueError, match="permutation"):
        ClassifierChain(schema, NaiveBayes, order=[0, 0, 1])
    with pytest.raises(ValueError, match="not both"):
        ClassifierChain(schema, NaiveBayes, order=[0, 1, 2], seed=1)
    with pytest.raises(ValueError, match="multi-label schema"):
        BinaryRelevance(NumpyStream(X, Y[:, 0]).get_schema(), NaiveBayes)


ARFF = """% a comment
@relation 'toy: -C -2'
@attribute rain {0,1}
@attribute wind {0,1}
@attribute temp numeric
@attribute 'sky colour' {grey, blue}
@data
1,0,12.5,grey
0,1,20,blue
0,0,?,'blue'
"""


def test_reader_arff_dense_sparse_and_csv(tmp_path):
    (tmp_path / "toy.arff").write_text(ARFF)
    stream = multilabel_stream_from_file(tmp_path / "toy.arff", labels=-2)
    schema = stream.get_schema()
    assert schema.label_names == ["rain", "wind"] and schema.feature_names == ["temp", "sky colour"]
    assert schema.get_nominal_attributes() == {"sky colour": ["grey", "blue"]}
    rows = list(stream)
    assert [r.y_labels.tolist() for r in rows] == [[1, 0], [0, 1], [0, 0]]
    assert rows[0].x.tolist() == [12.5, 0.0] and rows[1].x.tolist() == [20.0, 1.0] and np.isnan(rows[2].x[0])

    sparse = ARFF.split("@data")[0] + "@data\n{0 1, 2 12.5}\n{1 1, 2 20, 3 blue}\n{3 blue}\n"
    (tmp_path / "sparse.arff").write_text(sparse)
    rows = list(multilabel_stream_from_file(tmp_path / "sparse.arff", labels=["rain", "wind"]))
    assert [r.y_labels.tolist() for r in rows] == [[1, 0], [0, 1], [0, 0]] and rows[1].x.tolist() == [20.0, 1.0] and rows[2].x[0] == 0.0

    (tmp_path / "toy.csv").write_text("temp,humidity,rain,wind\n12.5,80,1,0\n20,40,0,1\n")
    stream = multilabel_stream_from_file(tmp_path / "toy.csv", labels=2)
    assert stream.get_schema().label_names == ["rain", "wind"] and len(stream) == 2
    assert stream.next_instance().x.tolist() == [12.5, 80.0]


def test_reader_errors(tmp_path):
    (tmp_path / "toy.csv").write_text("a,b,c\n1,2,0\n3,4,2\n")
    with pytest.raises(ValueError, match="only 0 and 1"):
        multilabel_stream_from_file(tmp_path / "toy.csv", labels=1)
    with pytest.raises(ValueError, match="not in the file"):
        multilabel_stream_from_file(tmp_path / "toy.csv", labels=["z"])
    with pytest.raises(ValueError, match="at least one must be a feature"):
        multilabel_stream_from_file(tmp_path / "toy.csv", labels=3)
    with pytest.raises(ValueError, match="unsupported file type"):
        multilabel_stream_from_file(tmp_path / "toy.txt", labels=1)
    (tmp_path / "bad.arff").write_text("@relation r\n@attribute f numeric\n@attribute l {yes,no}\n@data\n1,yes\n")
    with pytest.raises(ValueError, match="labels must be 0 and 1"):
        multilabel_stream_from_file(tmp_path / "bad.arff", labels=1)


def test_ensemble_of_chains():
    from fugaxml.classifier import NaiveBayes
    from fugaxml.evaluation import prequential_evaluation
    from fugaxml.multilabel import EnsembleOfChains

    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    Y = np.stack([X[:, 0] > 0, X[:, 1] > 0, (X[:, 0] > 0) & (X[:, 2] > 0)], axis=1).astype(int)
    stream = MultiLabelNumpyStream(X, Y)
    ensemble = EnsembleOfChains(stream.get_schema(), NaiveBayes, n_chains=5, seed=3)
    assert len({tuple(chain.order) for chain in ensemble.chains}) > 1, "the chains differ in their order"
    result = prequential_evaluation(stream, ensemble)
    assert result.cumulative.metrics_dict()["macro_f1"] > 80
    stream.restart()
    instance = stream.next_instance()
    proba = ensemble.predict_proba(instance)
    assert proba.shape == (3,) and set(np.round(proba * 5)) <= {0, 1, 2, 3, 4, 5} and np.array_equal(ensemble.predict(instance), (proba >= 0.5).astype(int))
    again = EnsembleOfChains(stream.get_schema(), NaiveBayes, n_chains=5, seed=3)
    stream.restart()
    for i in stream:
        again.train(i)
    assert np.array_equal(again.predict_proba(instance), proba), "the same seed gives the same ensemble"
    with pytest.raises(ValueError, match="at least 1"):
        EnsembleOfChains(stream.get_schema(), NaiveBayes, n_chains=0)
