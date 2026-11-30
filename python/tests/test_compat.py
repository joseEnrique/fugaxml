"""Tests of the CapyMOA-style API (`fugaxml.stream`, `.classifier`,
`.evaluation`, `.drift.detectors`).

Where CapyMOA is installed (and a JVM is available) the same code is also
run against CapyMOA itself and the outputs are compared.
"""
import importlib
import os
import pickle

import numpy as np
import pytest

import fugaxml as rs
from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree, NaiveBayes, OnlineBagging
from fugaxml.classifier import load as load_learner
from fugaxml.core import Instance, LabeledInstance
from fugaxml.drift.detectors import ADWIN
from fugaxml.evaluation import (
    ClassificationEvaluator,
    ClassificationWindowedEvaluator,
    PrequentialResults,
    prequential_evaluation,
    prequential_evaluation_multiple_learners,
)
from fugaxml.stream import ARFFStream, CSVStream, NumpyStream, Schema, stream_from_file


def make_xy(n=3000, seed=0, k=3, nf=4):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, nf)) * 2
    y = rng.integers(0, k, size=n)
    return centers[y] + rng.normal(size=(n, nf)), y


@pytest.fixture(scope="module")
def capymoa():
    """The real CapyMOA modules, or skip."""
    try:
        mods = {name: importlib.import_module(f"capymoa.{name}") for name in ("stream", "classifier", "evaluation")}
        mods["detectors"] = importlib.import_module("capymoa.drift.detectors")
        return mods
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


# ------------------------------------------------------------------ schema / instances / streams
def test_schema_from_custom_and_queries():
    s = Schema.from_custom(
        features=["f1", "f2", "class"], target="class",
        categories={"class": ["yes", "no"], "f1": ["low", "medium", "high"]}, name="example",
    )
    assert s.get_label_values() == ["yes", "no"] and s.get_label_indexes() == [0, 1]
    assert s.get_num_attributes() == 2 and s.get_num_classes() == 2
    assert s.get_num_nominal_attributes() == 1 and s.get_num_numeric_attributes() == 1
    assert s.get_nominal_attributes() == {"f1": ["low", "medium", "high"]}
    assert s.get_numeric_attributes() == ["f2"]
    assert s.get_value_for_index(1) == "no" and s.get_value_for_index(None) is None
    assert s.get_index_for_label("no") == 1
    assert s.is_classification() and not s.is_regression()
    assert s.is_y_index_in_range(1) and not s.is_y_index_in_range(2) and not s.is_y_index_in_range(-1)
    assert s.dataset_name == "example" and s.shape == (2,) and s.categorical == [3, 0]
    assert str(s) == "@relation example\n\n@attribute f1 {low,medium,high}\n@attribute f2 numeric\n@attribute class {yes,no}\n\n@data"
    assert s.is_compatible_with(Schema.from_custom(["f1", "f2", "class"], "class", {"class": ["yes", "no"], "f1": ["low", "medium", "high"]}))
    assert not s.is_compatible_with(Schema.from_custom(["f1", "f2", "class"], "class", {"class": ["yes", "no"]}))
    with pytest.raises(ValueError):
        Schema.from_custom(["a", "b"], "c", {"c": ["x", "y"]})
    regression = Schema.from_custom(["a", "c"], "c")  # numeric target = regression
    assert regression.is_regression() and not regression.is_classification() and regression.get_num_attributes() == 1
    with pytest.raises(ValueError):
        Schema(["a"], ["only-one-class"])
    with pytest.raises(ValueError):
        Schema(["a", "a"], ["x", "y"])


def test_instances():
    s = Schema.from_custom(["a", "b", "class"], "class", {"class": ["neg", "pos"]})
    li = LabeledInstance.from_array(s, [1, 2.5], 1)
    assert li.x.dtype == np.float64 and li.x.tolist() == [1.0, 2.5]
    assert li.y_index == 1 and li.y_label == "pos" and li.schema is s
    assert Instance.from_array(s, np.array([0.0, 1.0])).x.shape == (2,)
    with pytest.raises(ValueError):
        LabeledInstance.from_array(s, [1.0, 2.0], 2)
    with pytest.raises(ValueError):
        LabeledInstance.from_array(s, [1.0, 2.0, 3.0], 0)
    assert "y_label='pos'" in repr(li)


def test_numpy_stream_protocol_and_labels():
    X, y = make_xy(50)
    labels = np.array(["cat", "ant", "bee"])[y]
    s = NumpyStream(X, labels, dataset_name="toy", feature_names=["a", "b", "c", "d"], target_name="animal")
    assert len(s) == 50 and s.get_schema().get_label_values() == ["ant", "bee", "cat"]
    assert s.get_schema().dataset_name == "toy" and s.get_schema().target_name == "animal"
    assert s.get_moa_stream() is None
    first = s.next_instance()
    assert isinstance(first, LabeledInstance) and first.y_label == labels[0]
    np.testing.assert_array_equal(first.x, X[0])
    rest = list(s)
    assert len(rest) == 49 and not s.has_more_instances()
    with pytest.raises(StopIteration):
        s.next_instance()
    s.restart()
    assert s.has_more_instances() and s.next_instance().y_label == labels[0]
    # The stream owns a frozen copy: the caller's array stays writable and independent.
    X[0, 0] = 123.0
    s.restart()
    assert s.next_instance().x[0] != 123.0
    with pytest.raises(ValueError):
        first.x[0] = 1.0
    # Default names and integer labels (as strings, like CapyMOA).
    s2 = NumpyStream(X, y)
    assert s2.get_schema().feature_names[0] == "attrib_0" and s2.get_schema().get_label_values() == ["0", "1", "2"]
    with pytest.raises(ValueError):
        NumpyStream(X, y[:10])
    with pytest.raises(ValueError):
        NumpyStream(X, np.zeros(50, dtype=int))
    numeric = NumpyStream(X, y, target_type="numeric")
    assert numeric.get_schema().is_regression() and numeric.next_instance().y_value == float(y[0])


def test_file_streams(tmp_path):
    arff = tmp_path / "toy.arff"
    arff.write_text(
        "@relation toy\n@attribute size numeric\n@attribute colour {red,green}\n@attribute class {no,yes}\n@data\n"
        "1.5,red,yes\n?,green,no\n3.0,?,yes\n"
    )
    s = stream_from_file(arff, dataset_name="Toy")
    assert isinstance(s, ARFFStream) and len(s) == 3
    sch = s.get_schema()
    assert sch.dataset_name == "Toy" and sch.get_nominal_attributes() == {"colour": ["red", "green"]}
    assert sch.get_label_values() == ["no", "yes"] and sch.categorical == [0, 2]
    rows = list(s)
    assert rows[0].y_label == "yes" and rows[0].x.tolist() == [1.5, 0.0]
    assert np.isnan(rows[1].x[0]) and np.isnan(rows[2].x[1])

    csv = tmp_path / "toy.csv"
    csv.write_text("size,colour,zip,label\n1.5,red,28001,spam\n,green,08001,ham\n3.0,red,28001,spam\n")
    c = stream_from_file(csv)
    assert isinstance(c, CSVStream)
    assert c.get_schema().get_label_values() == ["ham", "spam"]
    assert c.get_schema().get_nominal_attributes() == {"colour": ["green", "red"]}
    assert [i.y_label for i in c] == ["spam", "ham", "spam"]
    forced = CSVStream(csv, nominal=["zip"])
    assert forced.get_schema().get_nominal_attributes()["zip"] == ["08001", "28001"]
    first_col = CSVStream(tmp_path / "toy.csv", class_index=1)
    assert first_col.get_schema().get_label_values() == ["green", "red"]
    assert first_col.get_schema().feature_names == ["size", "zip", "label"]
    with pytest.raises(ValueError):
        stream_from_file(tmp_path / "toy.txt")
    with pytest.raises(OSError):
        stream_from_file(tmp_path / "missing.arff")


# ------------------------------------------------------------------ classifiers
LEARNERS = {
    "nb": lambda s: NaiveBayes(s),
    "ht": lambda s: HoeffdingTree(s),
    "bag": lambda s: OnlineBagging(s, ensemble_size=5),
    "arf": lambda s: AdaptiveRandomForestClassifier(s, ensemble_size=5),
}


@pytest.mark.parametrize("name", list(LEARNERS))
def test_train_predict_protocol(name):
    X, y = make_xy(1500)
    stream = NumpyStream(X, y)
    learner = LEARNERS[name](stream.get_schema())
    first = stream.next_instance()
    # Untrained: no vote, exactly like CapyMOA.
    assert learner.predict(first) is None and learner.predict_proba(first) is None
    learner.train(first)
    assert learner.predict(first) == first.y_index
    correct = 0
    for inst in stream:
        correct += learner.predict(inst) == inst.y_index
        learner.train(inst)
    assert correct / 1499 > 0.8
    proba = learner.predict_proba(first)
    assert proba.shape == (3,) and proba.sum() == pytest.approx(1.0) and int(np.argmax(proba)) == learner.predict(first)
    assert str(learner) == type(learner).__name__


@pytest.mark.parametrize("name", list(LEARNERS))
def test_fast_and_instance_loops_agree(name):
    """`optimise=True` (Rust loop) and `optimise=False` (Python loop) must
    produce identical metrics, windows and predictions."""
    X, y = make_xy(2600, seed=3)
    stream = NumpyStream(X, y)
    fast = prequential_evaluation(stream, LEARNERS[name](stream.get_schema()), window_size=500, store_predictions=True, store_y=True)
    slow = prequential_evaluation(stream, LEARNERS[name](stream.get_schema()), window_size=500, store_predictions=True, store_y=True, optimise=False)
    assert fast.cumulative.metrics_header() == slow.cumulative.metrics_header()
    np.testing.assert_array_equal(fast.cumulative.metrics(), slow.cumulative.metrics())
    np.testing.assert_array_equal(fast.cumulative.result_windows, slow.cumulative.result_windows)
    np.testing.assert_array_equal(fast.windowed.result_windows, slow.windowed.result_windows)
    assert len(fast.windowed.result_windows) == 6  # 5 full windows + the final partial one
    np.testing.assert_array_equal(fast.windowed.metrics(), slow.windowed.metrics())
    np.testing.assert_array_equal(fast.ground_truth_y(), slow.ground_truth_y())
    p_slow = np.array([0 if p is None else p for p in slow.predictions()])
    np.testing.assert_array_equal(fast.predictions(), p_slow)
    assert slow.predictions()[0] is None and fast.predictions()[0] == 0


def test_constructor_arguments_map_to_native_parameters():
    X, y = make_xy(4000, seed=5)
    stream = NumpyStream(X, y)
    sch = stream.get_schema()
    run = lambda learner: prequential_evaluation(stream, learner, window_size=None).cumulative.accuracy()  # noqa: E731
    # Same tree through both APIs.
    compat = HoeffdingTree(sch, grace_period=100, confidence=1e-5, leaf_prediction="NaiveBayes", disable_prepruning=False, stop_mem_management=False)
    acc = run(compat)
    native = rs.HoeffdingTree(4, 3, grace_period=100, split_confidence=1e-5, leaf_prediction="nb", max_bytes=33554433)
    assert acc == pytest.approx(native.prequential(stream._X, stream._y)["accuracy"] * 100, abs=1e-9)
    assert compat.native.n_nodes == native.n_nodes
    # leaf_prediction as int, Gini, binary splits
    assert run(HoeffdingTree(sch, leaf_prediction=0, split_criterion="GiniSplitCriterion", binary_split=True)) > 60
    # Ensembles: sizes, seeds, jobs, base learners.
    bag = OnlineBagging(sch, ensemble_size=7, base_learner=NaiveBayes(sch), number_of_jobs=2)
    assert bag.native.n_models == 7 and run(bag) > 80
    a1 = AdaptiveRandomForestClassifier(sch, ensemble_size=6, max_features="sqrt", number_of_jobs=-1, random_seed=3)
    a2 = AdaptiveRandomForestClassifier(sch, ensemble_size=6, max_features=2, lambda_param=1.0, disable_drift_detection=True, random_seed=3,
                                        base_learner=HoeffdingTree(sch, grace_period=30), drift_detection_method=ADWIN(1e-4))
    assert a1.native.n_models == 6 and a1.native.subspace_size == 3 and a1.native.n_jobs >= 1
    assert a2.native.subspace_size == 2 and run(a1) > 80 and run(a2) > 80 and a2.native.n_drifts == 0
    assert AdaptiveRandomForestClassifier(sch, ensemble_size=1, max_features=None).native.subspace_size == 2  # round(0.6 * 4)
    for bad in (dict(max_features=1.5), dict(max_features="log2"), dict(max_features=True)):
        with pytest.raises(ValueError):
            AdaptiveRandomForestClassifier(sch, **bad)
    for cls, kw in [
        (HoeffdingTree, dict(split_criterion="x")), (HoeffdingTree, dict(leaf_prediction="x")),
    ]:
        with pytest.raises(ValueError):
            cls(sch, **kw)
    for cls, kw in [
        (HoeffdingTree, dict(remove_poor_attrs=True)), (HoeffdingTree, dict(numeric_attribute_observer="Other")),
        (OnlineBagging, dict(CLI="-s 10")), (OnlineBagging, dict(minibatch_size=4)), (OnlineBagging, dict(base_learner=object())),
        (AdaptiveRandomForestClassifier, dict(base_learner=NaiveBayes(sch))),
    ]:
        with pytest.raises(NotImplementedError):
            cls(sch, **kw)
    with pytest.raises(ValueError):
        NaiveBayes(None)
    with pytest.raises(TypeError):
        NaiveBayes("schema")


# ------------------------------------------------------------------ evaluators
PAIRS = [(0, 0), (1, 0), (2, 2), (1, 1), (0, None), (2, 1)]
SCHEMA3 = Schema.from_custom(["a", "b", "class"], "class", {"class": ["x", "y", "z"]})
#: `metrics()` of CapyMOA 0.15.1 for PAIRS, after 6 and after 4 updates.
REF6 = [6.0, 66.6667, 50.0, 60.0, 33.3333, 66.6667, 65.5556, 80.0, 50.0, 66.6667, 66.6667, 72.2222, 66.6667, 50.0, 100.0, 66.6667, 66.6667, 100.0, 50.0, 50.0]
REF4 = [4.0, 75.0, 63.636, 66.667, 50.0, 75.0, 77.778, 66.667, 66.667, 100.0, 75.0, 83.333, 50.0, 100.0, 100.0, 75.0, 83.333, 100.0, 50.0, 100.0]
HEADER3 = ['instances', 'accuracy', 'kappa', 'kappa_t', 'kappa_m', 'f1_score', 'F1 Score macro (percent)', 'f1_score_0', 'f1_score_1',
           'f1_score_2', 'precision', 'Precision macro (percent)', 'precision_0', 'precision_1', 'precision_2', 'recall',
           'Recall macro (percent)', 'recall_0', 'recall_1', 'recall_2', 'roc_auc']


def test_cumulative_evaluator_matches_recorded_capymoa_values():
    ev = ClassificationEvaluator(SCHEMA3, window_size=4)
    for t, p in PAIRS:
        ev.update(t, p)
    assert ev.metrics_header() == HEADER3
    np.testing.assert_allclose(ev.metrics()[:-1], REF6, atol=1e-4)
    assert np.isnan(ev.metrics()[-1])
    np.testing.assert_allclose(ev.result_windows[0][:-1], REF4, atol=1e-3)
    assert ev.get_instances_seen() == 6 and len(ev.result_windows) == 1
    assert ev.accuracy() == pytest.approx(66.6667, abs=1e-4) and ev.kappa() == pytest.approx(50.0)
    assert ev.kappa_t() == pytest.approx(60.0) and ev.kappa_m() == pytest.approx(33.3333, abs=1e-4)
    assert ev.f1_score() == ev.precision() == ev.recall() == ev.accuracy()
    assert ev.recall_0() == pytest.approx(100.0) and ev["precision_2"] == pytest.approx(100.0)
    assert ev["accuracy"] == ev.accuracy() and ev.metrics_dict()["kappa"] == ev.kappa()
    assert ev.confusion_matrix().tolist() == [[2, 0, 0], [1, 1, 0], [0, 1, 1]]
    with pytest.raises(AttributeError):
        ev.not_a_metric
    with pytest.raises(KeyError):
        ev["not_a_metric"]
    with pytest.raises(TypeError):
        ev.update(0.5, 1)
    with pytest.raises(TypeError):
        ev.update(0, "1")
    ev.update(np.int64(1), 7)  # out of range = abstention -> scored as class 0
    assert ev.get_instances_seen() == 7
    strict = ClassificationEvaluator(SCHEMA3, allow_abstaining=False)
    with pytest.raises(ValueError):
        strict.update(0, 7)
    with pytest.raises(ValueError):
        ClassificationEvaluator(None)


def test_windowed_evaluator_semantics():
    ev = ClassificationWindowedEvaluator(SCHEMA3, window_size=4)
    for t, p in PAIRS:
        ev.update(t, p)
    # One complete window; `instances` counts everything seen.
    np.testing.assert_allclose(ev.result_windows[0][:-1], REF4, atol=1e-3)
    assert ev.accuracy() == [pytest.approx(75.0)] and ev.kappa_m() == [pytest.approx(50.0)]
    # Current window = the last 4 pairs: (2,2) (1,1) (0,0) (2,1) -> 75 %.
    now = ev.metrics_dict()
    assert now["instances"] == 6 and now["accuracy"] == pytest.approx(75.0)
    assert ev.recall_2() == [pytest.approx(100.0)]
    binary = Schema.from_custom(["a", "class"], "class", {"class": ["n", "p"]})
    b = ClassificationEvaluator(binary)
    for t, p in [(1, 1), (1, 0), (0, 0), (0, 0), (1, 1), (0, 1)]:
        b.update(t, p)
    assert b.roc_auc() == pytest.approx(2 / 3)


def test_prequential_results_object(tmp_path):
    X, y = make_xy(2300, seed=8)
    stream = NumpyStream(X, y, dataset_name="blobs")
    learner = HoeffdingTree(stream.get_schema())
    r = prequential_evaluation(stream, learner, window_size=1000, store_predictions=True, store_y=True)
    assert isinstance(r, PrequentialResults)
    assert r.learner == "HoeffdingTree" and r.stream is stream and r.max_instances() is None
    assert r.wallclock() > 0 and r.cpu_time() >= 0
    assert r.cumulative.get_instances_seen() == 2300
    assert r.accuracy() == r.cumulative.accuracy() == r["accuracy"] and r["cumulative"] is r.cumulative
    assert r["learner"] == "HoeffdingTree" and r["wallclock"] == r.wallclock()
    assert len(r.predictions()) == len(r.ground_truth_y()) == 2300
    assert r.accuracy() == pytest.approx((r.predictions() == r.ground_truth_y()).mean() * 100)
    df = r.metrics_per_window()
    assert list(df["instances"]) == [1000.0, 2000.0, 2300.0] and list(df.columns) == r.windowed.metrics_header()
    assert list(r.cumulative.metrics_per_window()["instances"]) == [1000.0, 2000.0]
    assert r.windowed.accuracy() == list(df["accuracy"])
    with pytest.raises(KeyError):
        r["nope"]
    with pytest.raises(AttributeError):
        r.nope
    with pytest.raises(RuntimeError):
        r.windowed.update(0, 0)
    # max_instances, restart_stream and window_size=None
    r2 = prequential_evaluation(stream, HoeffdingTree(stream.get_schema()), max_instances=700, window_size=None)
    assert r2.cumulative.get_instances_seen() == 700 and r2.windowed is None and r2.max_instances() == 700
    assert r2.predictions() is None and r2.ground_truth_y() is None
    r3 = prequential_evaluation(stream, learner, max_instances=600, restart_stream=False, window_size=None)
    assert r3.cumulative.get_instances_seen() == 600  # continues after the 700 consumed by r2
    assert prequential_evaluation(stream, learner, restart_stream=False, window_size=None).cumulative.get_instances_seen() == 1000
    with pytest.raises(ValueError):
        prequential_evaluation(stream, learner, window_size=0)
    other = NumpyStream(X[:, :3], y)
    with pytest.raises(ValueError):
        prequential_evaluation(other, learner)
    # Files
    r.write_to_file(str(tmp_path), "out")
    assert sorted(os.listdir(tmp_path / "out")) == ["cumulative_results.csv", "ground_truth_y_and_predictions.csv", "windowed_results.csv"]
    assert (tmp_path / "out" / "cumulative_results.csv").read_text().splitlines()[0].startswith("instances,accuracy,kappa")
    assert len((tmp_path / "out" / "ground_truth_y_and_predictions.csv").read_text().splitlines()) == 2301
    with pytest.raises(ValueError):
        r.write_to_file(str(tmp_path), "out")


def test_multiple_learners_and_custom_learner():
    X, y = make_xy(1500, seed=2)
    stream = NumpyStream(X, y)
    sch = stream.get_schema()

    class AlwaysZero:  # any object with predict/train works through the generic loop
        def __init__(self):
            self.trained = 0

        def predict(self, instance):
            return 0

        def train(self, instance):
            self.trained += 1

        def __str__(self):
            return "AlwaysZero"

    dummy = AlwaysZero()
    res = prequential_evaluation_multiple_learners(stream, {"nb": NaiveBayes(sch), "ht": HoeffdingTree(sch), "zero": dummy}, window_size=500)
    assert set(res) == {"nb", "ht", "zero"} and dummy.trained == 1500
    assert res["zero"].accuracy() == pytest.approx((y == 0).mean() * 100)
    assert res["zero"].kappa() == pytest.approx(0.0) and res["zero"].learner == "AlwaysZero"
    assert res["nb"].accuracy() > 85 and res["ht"].accuracy() > 85


def test_plot_windowed_results(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from fugaxml.evaluation.visualization import plot_windowed_results

    X, y = make_xy(3000, seed=4)
    stream = NumpyStream(X, y)
    sch = stream.get_schema()
    a = prequential_evaluation(stream, NaiveBayes(sch), window_size=500)
    b = prequential_evaluation(stream, HoeffdingTree(sch), window_size=500)
    out = plot_windowed_results(a, b, metric="accuracy", figure_path=str(tmp_path), figure_name="acc", plot_title="t", xlabel="x", ylabel="y")
    assert out == str(tmp_path / "acc.pdf") and os.path.getsize(out) > 1000
    png = plot_windowed_results(a, metric="kappa", figure_path=str(tmp_path), figure_name="k.png", ymin=0, ymax=100)
    assert png.endswith("k.png") and open(png, "rb").read(4) == b"\x89PNG"
    default = plot_windowed_results(a, metric="recall_0", figure_path=str(tmp_path))
    assert os.path.basename(default) == "recall_0_windowed.pdf"
    assert plot_windowed_results(a, metric="nope", figure_path=str(tmp_path)) is None
    fig = plot_windowed_results(a, b, metric="accuracy", save_only=False)
    assert len(fig.axes[0].lines) == 2 and fig.axes[0].get_legend() is not None
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), a.windowed.accuracy())
    with pytest.raises(TypeError):
        plot_windowed_results("not results", metric="accuracy")


# ------------------------------------------------------------------ drift
def test_adwin_wrapper():
    d = ADWIN(delta=0.002)
    for v in [0] * 300 + [1] * 200:
        d.add_element(v)
    assert d.detection_index and d.detection_index[0] > 300 and d.detection_index[0] % 32 == 0
    assert d.warning_index == [] and not d.detected_warning()
    assert d.idx == 500 and len(d.data) == 500 and d.get_params() == {"delta": 0.002}
    assert d.estimation > 0.9 and d.width < 300
    flags = []
    e = ADWIN()
    for v in [0] * 300 + [1] * 200:
        e.add_element(v)
        flags.append(e.detected_change())
    assert [i + 1 for i, f in enumerate(flags) if f] == d.detection_index
    # A drop of the mean shrinks the window but is not reported (MOA semantics).
    before = list(d.detection_index)
    for v in [0] * 400:
        d.add_element(v)
    assert d.detection_index == before and d.estimation < 0.1
    d.reset()
    assert d.width == 0 and d.detection_index and not d.detected_change()
    d.reset(clean_history=True)
    assert d.detection_index == [] and d.idx == 0


# ------------------------------------------------------------------ persistence
@pytest.mark.parametrize("name", list(LEARNERS))
def test_save_load_and_pickle_preserve_the_model_exactly(name, tmp_path):
    X, y = make_xy(4000, seed=6)
    stream = NumpyStream(X, y)
    learner = LEARNERS[name](stream.get_schema())
    prequential_evaluation(stream, learner, max_instances=2500, window_size=None)

    path = tmp_path / "model.bin"
    learner.save(path)
    restored = load_learner(path)
    clone = pickle.loads(pickle.dumps(learner))
    for other in (restored, clone):
        assert type(other) is type(learner) and other.schema == learner.schema
        np.testing.assert_array_equal(other.native.predict_proba(stream._X[:300]), learner.native.predict_proba(stream._X[:300]))
    # Continuing the stream gives identical results for original and restored models.
    a = prequential_evaluation(stream, learner, restart_stream=False, window_size=None, store_predictions=True)
    stream.restart(); stream._take(2500)
    b = prequential_evaluation(stream, restored, restart_stream=False, window_size=None, store_predictions=True)
    np.testing.assert_array_equal(a.predictions(), b.predictions())
    assert a.cumulative.metrics()[:5] == b.cumulative.metrics()[:5]
    with pytest.raises(TypeError):
        (tmp_path / "x.bin").write_bytes(pickle.dumps({"not": "a learner"}))
        load_learner(tmp_path / "x.bin")


# ------------------------------------------------------------------ against the real CapyMOA
def _capy_stream(capymoa, X, y):
    return capymoa["stream"].NumpyStream(X, y)


def test_same_code_gives_same_metrics_as_capymoa_evaluators(capymoa):
    rng = np.random.default_rng(11)
    for k in (2, 3, 5):
        names = [str(i) for i in range(k)]
        ours_schema = Schema.from_custom(["a", "class"], "class", {"class": names})
        theirs_schema = capymoa["stream"].Schema.from_custom(["a", "class"], "class", {"class": names})
        truth = rng.integers(0, k, size=700)
        pred = np.where(rng.random(700) < 0.6, truth, rng.integers(0, k, size=700))
        mine = (ClassificationEvaluator(ours_schema, window_size=150), ClassificationWindowedEvaluator(ours_schema, window_size=150))
        theirs = (capymoa["evaluation"].ClassificationEvaluator(theirs_schema, window_size=150),
                  capymoa["evaluation"].ClassificationWindowedEvaluator(theirs_schema, window_size=150))
        for t, p in zip(truth.tolist(), pred.tolist()):
            p = None if rng.random() < 0.02 else p
            for ev in (*mine, *theirs):
                ev.update(t, p)
        for a, b in zip(mine, theirs):
            assert a.metrics_header() == list(b.metrics_header())
            np.testing.assert_allclose(a.metrics(), np.array(b.metrics(), dtype=float), rtol=1e-9, atol=1e-9, equal_nan=True)
            np.testing.assert_allclose(np.array(a.result_windows), np.array(b.result_windows, dtype=float), rtol=1e-9, atol=1e-9, equal_nan=True)
            assert len(a.result_windows) == 4


def test_drop_in_script_matches_capymoa_on_deterministic_learners(capymoa):
    """The same script, run once with CapyMOA modules and once with ours.
    Naive Bayes is deterministic and numerically identical; the Hoeffding
    Tree is compared in MOA-compatibility mode."""
    X, y = make_xy(6000, seed=21, k=3, nf=5)

    def script(stream_mod, clf_mod, eval_mod, learner_name, **kw):
        stream = stream_mod.NumpyStream(X, y)
        learner = getattr(clf_mod, learner_name)(stream.get_schema(), **kw)
        return eval_mod.prequential_evaluation(stream, learner, window_size=1000, store_predictions=True, store_y=True)

    import fugaxml.classifier as rc
    import fugaxml.evaluation as re_
    import fugaxml.stream as rst

    for learner_name, ours_kw in (("NaiveBayes", {}), ("HoeffdingTree", {"nb_zero_fallback": False})):
        theirs = script(capymoa["stream"], capymoa["classifier"], capymoa["evaluation"], learner_name)
        ours = script(rst, rc, re_, learner_name, **ours_kw)
        t_pred = np.array([0 if p is None else p for p in theirs.predictions()])
        agreement = (ours.predictions() == t_pred).mean()
            # NB differs only in the first instances, where every class still has
            # zero likelihood: MOA then predicts class 0, fugaxml the prior's
            # majority class (measured: 2 of 6000). HT: allow 0.5 %.
        assert agreement >= (0.999 if learner_name == "NaiveBayes" else 0.995), (learner_name, agreement)
        assert ours.cumulative.metrics_header() == list(theirs.cumulative.metrics_header())
        tol = 0.05 if learner_name == "NaiveBayes" else 0.5
        for metric in ("accuracy", "kappa", "kappa_t", "kappa_m"):
            assert getattr(ours.cumulative, metric)() == pytest.approx(getattr(theirs.cumulative, metric)(), abs=tol), metric
        ours_w, theirs_w = ours.metrics_per_window(), theirs.metrics_per_window()
        assert list(ours_w.columns) == list(theirs_w.columns) and list(ours_w["instances"]) == list(theirs_w["instances"])
        np.testing.assert_allclose(ours_w["accuracy"], theirs_w["accuracy"], atol=0.25 if learner_name == "NaiveBayes" else 1.5)
        np.testing.assert_array_equal(ours.ground_truth_y(), theirs.ground_truth_y())


def test_untrained_prediction_and_schema_text_match_capymoa(capymoa):
    X, y = make_xy(20)
    ours, theirs = NumpyStream(X, y), _capy_stream(capymoa, X, y)
    assert ours.get_schema().get_label_values() == list(theirs.get_schema().get_label_values())
    assert ours.get_schema().get_num_attributes() == theirs.get_schema().get_num_attributes()
    a, b = ours.next_instance(), theirs.next_instance()
    np.testing.assert_array_equal(a.x, b.x)
    assert (a.y_index, a.y_label) == (b.y_index, b.y_label)
    mine, moa = HoeffdingTree(ours.get_schema()), capymoa["classifier"].HoeffdingTree(theirs.get_schema())
    assert mine.predict(a) is None and moa.predict(b) is None
    assert mine.predict_proba(a) is None and moa.predict_proba(b) is None
    mine.train(a); moa.train(b)
    assert mine.predict(a) == moa.predict(b)
    np.testing.assert_allclose(mine.predict_proba(a), moa.predict_proba(b))
    custom = dict(features=["f1", "f2", "class"], target="class", categories={"class": ["yes", "no"], "f1": ["low", "medium", "high"]}, name="ex")
    assert str(Schema.from_custom(**custom)).split() == str(capymoa["stream"].Schema.from_custom(**custom)).split()


def test_adwin_detections_match_capymoa(capymoa):
    rng = np.random.default_rng(3)
    data = np.concatenate([rng.random(1500) < 0.2, rng.random(1500) < 0.7, rng.random(1500) < 0.3]).astype(float)
    ours, theirs = ADWIN(delta=0.002), capymoa["detectors"].ADWIN(delta=0.002)
    for v in data.tolist():
        ours.add_element(v)
        theirs.add_element(v)
    assert ours.detection_index == list(theirs.detection_index)
    assert len(ours.detection_index) >= 2


def test_missing_values_match_capymoa_in_moa_mode(capymoa):
    """With `missing_split="stop"` and `nb_zero_fallback=False` the tree treats
    missing values like MOA's; the default mode must be at least as accurate."""
    X, y = make_xy(8000, seed=33, k=3, nf=5)
    X = X.copy()
    X[np.random.default_rng(1).random(X.shape) < 0.1] = np.nan

    import fugaxml.classifier as rc
    import fugaxml.evaluation as re_
    import fugaxml.stream as rst

    def run(stream_mod, clf_mod, eval_mod, **kw):
        stream = stream_mod.NumpyStream(X, y)
        learner = clf_mod.HoeffdingTree(stream.get_schema(), **kw)
        return eval_mod.prequential_evaluation(stream, learner, window_size=1000, store_predictions=True, store_y=True)

    theirs = run(capymoa["stream"], capymoa["classifier"], capymoa["evaluation"])
    moa_mode = run(rst, rc, re_, nb_zero_fallback=False, missing_split="stop")
    default = run(rst, rc, re_)
    t_pred = np.array([0 if p is None else p for p in theirs.predictions()])
    agreement = (moa_mode.predictions() == t_pred).mean()
    print("agreement", agreement, "accuracy capymoa/moa-mode/default",
          theirs.cumulative.accuracy(), moa_mode.cumulative.accuracy(), default.cumulative.accuracy())
    assert agreement >= 0.995, agreement
    assert default.cumulative.accuracy() >= theirs.cumulative.accuracy()


# ---------------------------------------------------------------- batch 2 of algorithms
def _error_streams(n_streams=4):
    rng = np.random.default_rng(0)
    segments = [(3000, 0.1), (2000, 0.6), (3000, 0.2), (2000, 0.05), (2000, 0.5)]
    return [np.concatenate([(rng.random(n) < p).astype(float) for n, p in segments]) for _ in range(n_streams)]


DETECTORS = ["DDM", "EDDM", "RDDM", "PageHinkley", "CUSUM", "HDDMAverage", "HDDMWeighted", "GeometricMovingAverage", "EWMAChart", "STEPD"]
SECOND_CHANGE = ("DDM", "EDDM", "RDDM", "HDDMAverage", "HDDMWeighted", "EWMAChart", "STEPD")


def _make_detector(module, name):
    # With its default lambda_ = 1 the geometric moving average cannot fire
    # on a 0/1 stream (neither does MOA's), so it is tested with 0.25.
    cls = getattr(module, name)
    return cls(lambda_=0.25) if name == "GeometricMovingAverage" else cls()


@pytest.mark.parametrize("name", DETECTORS)
def test_detectors_have_capymoa_interface_and_detect(name):
    import fugaxml.drift.detectors as rd

    d = _make_detector(rd, name)
    stream = _error_streams(1)[0]
    for v in stream:
        d.add_element(float(v))
        assert d.detected_change() == (bool(d.detection_index) and d.detection_index[-1] == d.idx)
    assert d.idx == len(stream) and len(d.data) == len(stream)
    # Error 0.1 -> 0.6 at instance 3000: every detector must find it.
    assert any(3000 < i <= 3800 for i in d.detection_index), d.detection_index
    # The later change 0.05 -> 0.5 at 10000 is only found by the detectors
    # that adapt their reference quickly; Page-Hinkley and CUSUM compare
    # against the mean since their last reset and miss it (so do MOA's).
    if name in SECOND_CHANGE:
        assert any(10000 < i <= 10800 for i in d.detection_index), d.detection_index
    assert isinstance(d.get_params(), dict) and name in str(d)
    first = list(d.detection_index)
    d.reset(clean_history=True)
    assert d.detection_index == [] and d.idx == 0 and not d.detected_change()
    for v in stream:
        d.add_element(float(v))
    assert d.detection_index == first


@pytest.mark.parametrize("name", DETECTORS)
def test_detectors_give_capymoa_detections(capymoa, name):
    """Same error streams, same detection (and, where they exist, warning)
    positions as the MOA detectors behind CapyMOA."""
    import fugaxml.drift.detectors as rd

    for stream in _error_streams():
        ours, theirs = _make_detector(rd, name), _make_detector(capymoa["detectors"], name)
        for v in stream:
            ours.add_element(float(v))
            theirs.add_element(float(v))
        assert ours.detection_index == list(theirs.detection_index), name
        assert len(ours.detection_index) >= 1


def test_detector_parameters_and_pickle():
    import pickle

    import fugaxml as rs
    import fugaxml.drift.detectors as rd

    stream = _error_streams(1)[0]
    strict, loose = rd.DDM(out_control_level=4.0), rd.DDM(out_control_level=2.5)
    for v in stream:
        strict.add_element(float(v))
        loose.add_element(float(v))
    assert len(loose.detection_index) > len(strict.detection_index)
    assert rd.HDDMAverage(test_type="One-sided").get_params()["two_sided"] is False
    with pytest.raises(ValueError):
        rd.HDDMAverage(test_type="both")
    with pytest.raises(ValueError, match="unknown detector"):
        rs.Detector("nope")
    with pytest.raises(TypeError, match="unexpected parameter"):
        rs.Detector("ddm", delta=1.0)
    with pytest.raises(ValueError):
        rs.Detector("page_hinkley", lambda_=-1.0)
    for kind in ("ddm", "eddm", "page_hinkley", "cusum", "hddm_a", "geometric_moving_average", "ewma_chart", "stepd", "hddm_w", "rddm"):
        a = rs.Detector(kind)
        head = a.update_many(stream[:5000])
        b = pickle.loads(pickle.dumps(a))
        np.testing.assert_array_equal(a.update_many(stream[5000:]), b.update_many(stream[5000:]))
        np.testing.assert_array_equal(rs.Detector(kind).update_many(stream)[: len(head)], head)


NEW_LEARNERS = {
    "MajorityClass": {},
    "NoChange": {},
    "KNN": {"k": 3, "window_size": 300},
    "OnlineAdwinBagging": {"ensemble_size": 5},
    "LeveragingBagging": {"ensemble_size": 5},
    "OzaBoost": {"boosting_iterations": 5},
    "DynamicWeightedMajority": {},
    "OnlineSmoothBoost": {"boosting_iterations": 5},
    "StreamingRandomPatches": {"ensemble_size": 5},
    "SGDClassifier": {},
    "PassiveAggressiveClassifier": {},
    "EFDT": {},
    "HoeffdingAdaptiveTree": {},
}


@pytest.mark.parametrize("name", list(NEW_LEARNERS))
def test_new_learners_work_in_both_evaluation_paths(name, tmp_path):
    import fugaxml.classifier as rc
    from fugaxml.evaluation import prequential_evaluation
    from fugaxml.stream import NumpyStream

    X, y = make_xy(3000, seed=5, k=3, nf=4)
    stream = NumpyStream(X, y)
    make = lambda: getattr(rc, name)(stream.get_schema(), **NEW_LEARNERS[name])  # noqa: E731
    fast = prequential_evaluation(stream, make(), window_size=500, store_predictions=True)
    slow = prequential_evaluation(stream, make(), window_size=500, store_predictions=True, optimise=False)
    f, s = fast.predictions(), np.array([0 if p is None else p for p in slow.predictions()])
    np.testing.assert_array_equal(f, s)
    assert fast.cumulative.accuracy() == pytest.approx(slow.cumulative.accuracy())
    floor = {"MajorityClass": 30.0, "NoChange": 30.0}.get(name, 85.0)
    assert fast.cumulative.accuracy() > floor, fast.cumulative.accuracy()

    learner = make()
    rows = list(NumpyStream(X[:500], y[:500]))
    assert learner.predict(rows[0]) is None and learner.predict_proba(rows[0]) is None
    for inst in rows:
        learner.train(inst)
    learner.save(tmp_path / "m.pkl")
    again = rc.load(tmp_path / "m.pkl")
    for inst in rows[:50]:
        np.testing.assert_array_equal(learner.predict_proba(inst), again.predict_proba(inst))
        assert learner.predict_proba(inst).sum() == pytest.approx(1.0)


def test_new_learners_reject_unsupported_arguments():
    import fugaxml.classifier as rc
    from fugaxml.stream import NumpyStream

    X, y = make_xy(50)
    schema = NumpyStream(X, y).get_schema()
    with pytest.raises(NotImplementedError):
        rc.KNN(schema, CLI="-k 3")
    with pytest.raises(NotImplementedError):
        rc.LeveragingBagging(schema, number_of_jobs=4)
    with pytest.raises(NotImplementedError):
        rc.OnlineAdwinBagging(schema, minibatch_size=10)
    with pytest.raises(NotImplementedError):
        rc.OzaBoost(schema, base_learner=rc.KNN(schema))
    with pytest.raises(ValueError):
        rc.KNN(schema, k=0)
    assert rc.OzaBoost(schema, base_learner=rc.NaiveBayes(schema)).native.n_models == 10


def test_new_deterministic_learners_match_capymoa(capymoa):
    """MajorityClass and NoChange: identical predictions. KNN on numeric
    data: measured agreement 0.9997-1.0 (ties between equidistant
    neighbours); the test asks for 0.995."""
    import fugaxml.classifier as rc
    import fugaxml.evaluation as re_
    import fugaxml.stream as rst

    X, y = make_xy(4000, seed=8, k=3, nf=5)

    def run(stream_mod, clf_mod, eval_mod, name, **kw):
        stream = stream_mod.NumpyStream(X, y)
        learner = getattr(clf_mod, name)(stream.get_schema(), **kw)
        res = eval_mod.prequential_evaluation(stream, learner, store_predictions=True)
        return np.array([0 if p is None else p for p in res.predictions()])

    for name, kw, floor in (("MajorityClass", {}, 1.0), ("NoChange", {}, 1.0), ("KNN", {"k": 3, "window_size": 500}, 0.995)):
        theirs = run(capymoa["stream"], capymoa["classifier"], capymoa["evaluation"], name, **kw)
        ours = run(rst, rc, re_, name, **kw)
        # Before any training CapyMOA's NoChange/MajorityClass answer class 0 too.
        agreement = (ours == theirs).mean()
        print(name, agreement)
        assert agreement >= floor, (name, agreement)


@pytest.mark.parametrize("name,size_kw", [("OnlineAdwinBagging", "ensemble_size"), ("LeveragingBagging", "ensemble_size"), ("OzaBoost", "boosting_iterations"), ("StreamingRandomPatches", "ensemble_size")])
def test_new_ensembles_are_statistically_equivalent_to_capymoa(capymoa, name, size_kw):
    """Different random streams, so compare mean accuracy over 5 seeds.
    Measured differences (ours - CapyMOA) on three data sets are between
    -0.010 and +0.014 with seed standard deviations up to 0.010; the test
    allows 0.03."""
    import fugaxml.classifier as rc
    import fugaxml.evaluation as re_
    import fugaxml.stream as rst

    X, y = make_xy(6000, seed=13, k=4, nf=6)
    X = X * np.array([1.0, 1.0, 3.0, 1.0, 0.5, 2.0]) + np.random.default_rng(2).normal(size=X.shape)

    def mean_accuracy(stream_mod, clf_mod, eval_mod):
        accs = []
        for seed in range(1, 6):
            stream = stream_mod.NumpyStream(X, y)
            learner = getattr(clf_mod, name)(stream.get_schema(), random_seed=seed, **{size_kw: 10})
            accs.append(eval_mod.prequential_evaluation(stream, learner).cumulative.accuracy())
        return float(np.mean(accs))

    theirs = mean_accuracy(capymoa["stream"], capymoa["classifier"], capymoa["evaluation"])
    ours = mean_accuracy(rst, rc, re_)
    print(name, "capymoa", theirs, "ours", ours)
    assert abs(ours - theirs) < 3.0, (ours, theirs)


def test_dwm_and_smooth_boost_match_capymoa(capymoa):
    """Both are deterministic given their base learner. Measured agreement
    with CapyMOA on four data sets: DWM (Naive Bayes experts) 0.9992-1.0;
    OnlineSmoothBoost over MOA-mode Hoeffding trees 0.988-0.996 (the trees
    themselves agree to about 0.995). The test asks for 0.995 and 0.97."""
    import fugaxml.classifier as rc
    import fugaxml.evaluation as re_
    import fugaxml.stream as rst

    X, y = make_xy(6000, seed=17, k=3, nf=5)
    X = X + np.random.default_rng(3).normal(size=X.shape) * 1.5

    def run(stream_mod, learner_of):
        stream = stream_mod.NumpyStream(X, y)
        mod = capymoa["evaluation"] if stream_mod is capymoa["stream"] else re_
        res = mod.prequential_evaluation(stream, learner_of(stream.get_schema()), store_predictions=True)
        return np.array([0 if p is None else p for p in res.predictions()])

    cc = capymoa["classifier"]
    cases = {
        "DynamicWeightedMajority": (lambda s: cc.DynamicWeightedMajority(s), lambda s: rc.DynamicWeightedMajority(s), 0.995),
        "OnlineSmoothBoost": (
            lambda s: cc.OnlineSmoothBoost(s, boosting_iterations=10),
            lambda s: rc.OnlineSmoothBoost(
                s, boosting_iterations=10,
                base_learner=rc.HoeffdingTree(s, confidence=1e-7, disable_prepruning=False, stop_mem_management=False,
                                              nb_zero_fallback=False, missing_split="stop"),
            ),
            0.97,
        ),
    }
    for name, (theirs_of, ours_of, floor) in cases.items():
        theirs, ours = run(capymoa["stream"], theirs_of), run(rst, ours_of)
        agreement = (ours == theirs).mean()
        print(name, "agreement", agreement, "accuracy", (theirs == y).mean(), (ours == y).mean())
        assert agreement >= floor, (name, agreement)


def test_tree_growth_matches_capymoa_when_classes_are_unevenly_spread(capymoa):
    """Regression test. The Hoeffding bound of a leaf uses log2(length of
    its class vector); MOA gives each child of a split a vector only as long
    as the classes present in its branch, so branches holding few low-index
    classes split sooner. Inheriting the parent's length made our tree much
    smaller on Covertype (0.7706 accuracy against CapyMOA's 0.8058; 0.8074
    after the fix). Here: 6 classes where class index grows with feature 0."""
    import fugaxml.classifier as rc
    import fugaxml.evaluation as re_
    import fugaxml.stream as rst

    rng = np.random.default_rng(31)
    n = 30_000
    X = rng.random((n, 4))
    y = np.minimum((X[:, 0] * 6).astype(np.int64), 5)
    y = np.where(rng.random(n) < 0.15, np.minimum(y + (X[:, 1] > 0.5), 5), y)

    def run(stream_mod, clf_mod, eval_mod, **kw):
        stream = stream_mod.NumpyStream(X, y)
        learner = clf_mod.HoeffdingTree(stream.get_schema(), confidence=1e-7, disable_prepruning=False, stop_mem_management=False, **kw)
        res = eval_mod.prequential_evaluation(stream, learner, store_predictions=True)
        return np.array([0 if p is None else p for p in res.predictions()]), learner

    theirs, moa = run(capymoa["stream"], capymoa["classifier"], capymoa["evaluation"])
    ours, mine = run(rst, rc, re_, nb_zero_fallback=False, missing_split="stop")
    moa_nodes = {str(m.getName()): float(m.getValue()) for m in moa.moa_learner.getModelMeasurements()}["tree size (nodes)"]
    agreement = (ours == theirs).mean()
    print("nodes capymoa", moa_nodes, "ours", mine.native.n_nodes, "agreement", agreement,
          "accuracy", (theirs == y).mean(), (ours == y).mean())
    # Measured: 21 nodes on both sides and 0.9994 agreement; with the parent's
    # length inherited, 19 nodes and 0.9964.
    assert mine.native.n_nodes == moa_nodes
    assert agreement >= 0.998


def test_linear_classifiers_match_capymoa(capymoa):
    """CapyMOA wraps scikit-learn's SGDClassifier; ours is the same update in
    Rust. Measured on four data sets: identical predictions and weights equal
    to 1e-14 for PA-I, PA-II and SGD with hinge / modified Huber / squared
    hinge. With the logistic loss the two drift apart numerically even though
    the formulas are the same: identical predictions on Electricity and
    Covertype, 0.91-0.97 agreement and accuracy within 0.002 on `sea` and
    `rbf20`."""
    import fugaxml.classifier as rc
    import fugaxml.evaluation as re_
    import fugaxml.stream as rst

    X, y = make_xy(3000, seed=41, k=3, nf=5)
    cc = capymoa["classifier"]
    cases = [
        ("PassiveAggressiveClassifier", {}),
        ("PassiveAggressiveClassifier", {"loss": "squared_hinge", "max_step_size": 0.5}),
        ("SGDClassifier", {}),
        ("SGDClassifier", {"loss": "log_loss"}),
        ("SGDClassifier", {"loss": "modified_huber", "learning_rate": "constant", "eta0": 0.01}),
        ("SGDClassifier", {"loss": "squared_hinge", "learning_rate": "invscaling", "eta0": 0.01, "fit_intercept": False}),
        ("SGDClassifier", {"loss": "perceptron", "penalty": None}),
    ]
    for Xs, ys in ((X, y), (X[:, :3], (y > 0).astype(y.dtype))):  # 3 classes, then 2
        for name, kw in cases:
            preds, coefs = [], []
            for stream_mod, clf_mod, eval_mod in ((capymoa["stream"], cc, capymoa["evaluation"]), (rst, rc, re_)):
                stream = stream_mod.NumpyStream(Xs, ys)
                learner = getattr(clf_mod, name)(stream.get_schema(), **kw)
                res = eval_mod.prequential_evaluation(stream, learner, store_predictions=True)
                preds.append(np.array([0 if p is None else p for p in res.predictions()]))
                coefs.append(np.asarray(learner.sklearner.coef_ if hasattr(learner, "sklearner") else learner.native.coef))
            agreement = (preds[0] == preds[1]).mean()
            if kw.get("loss") == "log_loss":
                # Same formulas (the two are bit-identical for the first ~500
                # instances), but the logistic gradient is smooth, so a
                # last-bit rounding difference feeds back and grows. Measured
                # here: 1.0 (3 classes) and 0.979 (2 classes) agreement.
                assert agreement >= 0.95, (name, kw, agreement)
                assert abs((preds[0] == ys).mean() - (preds[1] == ys).mean()) < 0.01
            else:
                assert agreement == 1.0, (name, kw)
                np.testing.assert_allclose(coefs[1], coefs[0], rtol=1e-9, atol=1e-12, err_msg=f"{name} {kw}")


def test_linear_classifier_arguments():
    import fugaxml as rs
    import fugaxml.classifier as rc
    from fugaxml.stream import NumpyStream

    X, y = make_xy(50)
    schema = NumpyStream(X, y).get_schema()
    with pytest.raises(NotImplementedError):
        rc.SGDClassifier(schema, loss="huber")
    with pytest.raises(NotImplementedError):
        rc.SGDClassifier(schema, penalty="l1")
    with pytest.raises(ValueError):
        rc.PassiveAggressiveClassifier(schema, loss="log_loss")
    with pytest.raises(NotImplementedError):
        rc.PassiveAggressiveClassifier(schema, average=True)
    with pytest.raises(ValueError):
        rs.LinearClassifier(4, 3, alpha=-1.0)
    m = rs.LinearClassifier(4, 3)
    assert np.asarray(m.coef).shape == (3, 4) and len(m.intercept) == 3
    assert np.asarray(rs.LinearClassifier(4, 2).coef).shape == (1, 4)


def test_efdt_is_close_to_capymoa(capymoa):
    """EFDT follows the paper and what is known of MOA's implementation, but
    the trees are not identical. Measured on six data sets (45k-100k
    instances): accuracy difference (ours - CapyMOA) between -0.0004 and
    +0.010, agreement of predictions 0.914-0.9996. Here: the same order of
    magnitude on a smaller stream."""
    import fugaxml.classifier as rc
    import fugaxml.evaluation as re_
    import fugaxml.stream as rst

    X, y = make_xy(20_000, seed=23, k=4, nf=6)
    X = X + np.random.default_rng(5).normal(size=X.shape) * 1.5
    out = {}
    for label, stream_mod, clf_mod, eval_mod, kw in (
        ("capymoa", capymoa["stream"], capymoa["classifier"], capymoa["evaluation"], {}),
        ("ours", rst, rc, re_, {"nb_zero_fallback": False}),
        ("ours-ht", rst, rc, re_, None),
    ):
        stream = stream_mod.NumpyStream(X, y)
        learner = clf_mod.HoeffdingTree(stream.get_schema()) if kw is None else clf_mod.EFDT(stream.get_schema(), **kw)
        res = eval_mod.prequential_evaluation(stream, learner, store_predictions=True)
        out[label] = np.array([0 if p is None else p for p in res.predictions()])
    acc = {k: (v == y).mean() for k, v in out.items()}
    agreement = (out["capymoa"] == out["ours"]).mean()
    print("EFDT accuracy", acc, "agreement", agreement)
    assert abs(acc["ours"] - acc["capymoa"]) < 0.02
    assert agreement > 0.85


def test_hoeffding_adaptive_tree_is_close_to_capymoa_and_adapts(capymoa):
    """HAT trains its leaves with Poisson weights, so compare mean accuracy
    over seeds. Measured on six data sets (5 seeds, ours - CapyMOA): between
    -0.002 and +0.023, seed standard deviation up to 0.003. The stream here
    has an abrupt concept change, where HAT must beat the plain tree."""
    import fugaxml.classifier as rc
    import fugaxml.evaluation as re_
    import fugaxml.stream as rst

    X, y = make_xy(24_000, seed=29, k=3, nf=5)
    y = np.where(np.arange(len(y)) >= 12_000, (y + 1) % 3, y)  # labels rotate half-way

    def mean_accuracy(stream_mod, clf_mod, eval_mod, name, seeds):
        accs = []
        for seed in seeds:
            stream = stream_mod.NumpyStream(X, y)
            learner = getattr(clf_mod, name)(stream.get_schema(), random_seed=seed)
            accs.append(eval_mod.prequential_evaluation(stream, learner).cumulative.accuracy())
        return float(np.mean(accs))

    theirs = mean_accuracy(capymoa["stream"], capymoa["classifier"], capymoa["evaluation"], "HoeffdingAdaptiveTree", (1,))
    ours = mean_accuracy(rst, rc, re_, "HoeffdingAdaptiveTree", (1, 2, 3, 4, 5))
    plain = mean_accuracy(rst, rc, re_, "HoeffdingTree", (1,))
    print("HAT capymoa", theirs, "ours", ours, "plain tree", plain)
    assert abs(ours - theirs) < 2.0, (ours, theirs)
    assert ours > plain + 2.0, (ours, plain)


# ---------------------------------------------------------------- regression
def _regression_data(n=3500, nf=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, nf))
    y = 3 * X[:, 0] - 2 * X[:, 1] + np.sin(3 * X[:, 2]) + 0.5 * X[:, 3] * X[:, 4] + rng.normal(size=n) * 0.2 + np.linspace(0, 2, n)
    return X, y


REGRESSORS = [
    ("TargetMean", {}),
    ("FadingTargetMean", {}),
    ("FadingTargetMean", {"factor": 0.9}),
    ("NoChange", {}),
    ("KNNRegressor", {}),
    ("KNNRegressor", {"k": 5, "median": True, "window_size": 300}),
    ("SGDRegressor", {}),
    ("SGDRegressor", {"loss": "huber", "epsilon": 0.5, "learning_rate": "constant", "eta0": 0.01}),
    ("SGDRegressor", {"loss": "epsilon_insensitive", "learning_rate": "optimal"}),
    ("SGDRegressor", {"loss": "squared_epsilon_insensitive", "penalty": None, "fit_intercept": False}),
    ("PassiveAggressiveRegressor", {}),
    ("PassiveAggressiveRegressor", {"loss": "squared_epsilon_insensitive", "max_step_size": 0.5}),
]


@pytest.mark.parametrize("name,kw", REGRESSORS)
def test_regressors_match_capymoa(capymoa, name, kw):
    """Same predictions (to 1e-9) and the same cumulative and windowed
    metrics as CapyMOA, for every regressor implemented so far."""
    import importlib

    import fugaxml.evaluation as re_
    import fugaxml.regressor as rr
    import fugaxml.stream as rst

    X, y = _regression_data()
    results = []
    for stream_mod, reg_mod, eval_mod in (
        (capymoa["stream"], importlib.import_module("capymoa.regressor"), capymoa["evaluation"]),
        (rst, rr, re_),
    ):
        stream = stream_mod.NumpyStream(X, y, target_type="numeric")
        assert stream.get_schema().is_regression() and not stream.get_schema().is_classification()
        learner = getattr(reg_mod, name)(stream.get_schema(), **kw)
        results.append(eval_mod.prequential_evaluation(stream, learner, window_size=1000, store_predictions=True, store_y=True))
    theirs, ours = results
    t_pred = np.array([0.0 if p is None else p for p in theirs.predictions()], dtype=float)
    np.testing.assert_allclose(ours.predictions(), t_pred, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ours.ground_truth_y(), np.array(theirs.ground_truth_y(), dtype=float))
    assert ours.cumulative.metrics_header() == list(theirs.cumulative.metrics_header())
    np.testing.assert_allclose(ours.cumulative.metrics(), np.array(theirs.cumulative.metrics(), dtype=float), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        np.array(ours.windowed.metrics_per_window()), np.array(theirs.windowed.metrics_per_window(), dtype=float), rtol=1e-9, atol=1e-9
    )
    for metric in ("mae", "rmse", "rmae", "r2", "adjusted_r2"):
        assert getattr(ours.cumulative, metric)() == pytest.approx(getattr(theirs.cumulative, metric)(), rel=1e-9, abs=1e-9)
        assert ours[metric] == pytest.approx(theirs[metric], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("name,kw", REGRESSORS)
def test_regressors_fast_and_slow_paths_agree_and_pickle(name, kw, tmp_path):
    import fugaxml.regressor as rr
    from fugaxml.evaluation import prequential_evaluation
    from fugaxml.stream import NumpyStream

    X, y = _regression_data(1200)
    stream = NumpyStream(X, y, target_type="numeric")
    make = lambda: getattr(rr, name)(stream.get_schema(), **kw)  # noqa: E731
    fast = prequential_evaluation(stream, make(), window_size=500, store_predictions=True)
    slow = prequential_evaluation(stream, make(), window_size=500, store_predictions=True, optimise=False)
    np.testing.assert_array_equal(fast.predictions(), slow.predictions())
    assert fast.cumulative.metrics() == slow.cumulative.metrics()
    assert len(fast.windowed.metrics_per_window()) == 3  # 500, 1000 and the partial window

    learner = make()
    rows = list(NumpyStream(X[:300], y[:300], target_type="numeric"))
    assert learner.predict(rows[0]) == 0.0
    for inst in rows:
        learner.train(inst)
    learner.save(tmp_path / "r.pkl")
    again = rr.load(tmp_path / "r.pkl")
    for inst in rows[:30]:
        assert learner.predict(inst) == again.predict(inst)


def test_regression_api_errors():
    import fugaxml as rs
    import fugaxml.classifier as rc
    import fugaxml.regressor as rr
    from fugaxml.evaluation import RegressionEvaluator, RegressionWindowedEvaluator
    from fugaxml.stream import NumpyStream, Schema

    X, y = _regression_data(100)
    reg_schema = NumpyStream(X, y, target_type="numeric").get_schema()
    clf_schema = NumpyStream(X, (y > 0).astype(int)).get_schema()
    with pytest.raises(ValueError, match="classification"):
        rr.TargetMean(clf_schema)
    with pytest.raises(ValueError):
        NumpyStream(X, np.where(y > 0, np.nan, y), target_type="numeric")
    with pytest.raises(ValueError):
        NumpyStream(X, y, target_type="ordinal")
    with pytest.raises(NotImplementedError):
        rr.SGDRegressor(reg_schema, penalty="l1")
    with pytest.raises(ValueError):
        rr.PassiveAggressiveRegressor(reg_schema, loss="huber")
    with pytest.raises(ValueError):
        rr.FadingTargetMean(reg_schema, factor=0.0)
    with pytest.raises(ValueError, match="unknown regressor"):
        rs.Regressor("nope", 3)
    with pytest.raises(TypeError, match="unexpected parameter"):
        rs.Regressor("knn", 3, fading=0.5)
    m = rs.Regressor("linear", 6)
    with pytest.raises(ValueError):
        m.learn_one(X[0], float("nan"))
    with pytest.raises((TypeError, ValueError)):
        m.learn(X, y.astype(np.float32))
    assert Schema.from_custom(["a", "b", "t"], "t").is_regression()
    assert not reg_schema.is_compatible_with(clf_schema) and rc.Classifier is not None
    ev = RegressionEvaluator(schema=reg_schema)
    for target, pred in [(1.0, 0.0), (3.0, 2.0), (5.0, 7.0)]:
        ev.update(target, pred)
    assert ev.mae() == pytest.approx(4 / 3) and ev.rmse() == pytest.approx(2**0.5) and ev.r2() == pytest.approx(1 - 6 / 14)
    assert ev.metrics_dict()["instances"] == 3 and ev["rmae"] == pytest.approx(4 / 6)
    w = RegressionWindowedEvaluator(schema=reg_schema, window_size=2)
    for target, pred in [(1.0, 0.0), (3.0, 2.0), (5.0, 7.0), (4.0, 4.0)]:
        w.update(target, pred)
    assert w.mae() == [1.0, 1.0] and w.get_instances_seen() == 4


def test_rddm_matches_capymoa_on_long_streams_and_warnings(capymoa):
    """RDDM rebuilds its statistics when a concept gets long; that path only
    shows on long streams. Detections *and* warnings must be the same as
    CapyMOA's, also with small concept sizes that trigger many rebuilds."""
    import fugaxml.drift.detectors as rd

    rng = np.random.default_rng(3)
    stream = np.concatenate([(rng.random(n) < p).astype(float) for n, p in [(25000, 0.1), (10000, 0.3), (20000, 0.12), (8000, 0.4)]])
    for kw in ({}, {"max_size_concept": 5000, "min_size_concept": 1000, "warning_limit": 200}):
        ours, theirs = rd.RDDM(**kw), capymoa["detectors"].RDDM(**kw)
        for v in stream:
            ours.add_element(float(v))
            theirs.add_element(float(v))
        assert ours.detection_index == list(theirs.detection_index), kw
        assert ours.warning_index == list(theirs.warning_index), kw
        assert len(ours.detection_index) >= 3


# ---------------------------------------------------------------- anomaly detection
def _anomaly_data(seed, n=6000, nf=4, kind="three"):
    r = np.random.default_rng(seed)
    labels = (r.random(n) < 0.05).astype(np.int64)
    if kind == "three":
        centres = np.array([[0.2] * nf, [0.5] * nf, [0.8] * nf])
        X = np.clip(centres[r.integers(0, 3, size=n)] + r.normal(size=(n, nf)) * 0.04, 0, 1)
    else:
        X = np.clip(0.3 + r.normal(size=(n, nf)) * 0.12, 0, 1)
    X[labels == 1] = r.random((int(labels.sum()), nf))
    return X, labels


def test_half_space_trees_api_and_reproducibility(tmp_path):
    import pickle

    import fugaxml as rs
    import fugaxml.anomaly as ra
    from fugaxml.evaluation import prequential_evaluation_anomaly
    from fugaxml.stream import NumpyStream

    X, labels = _anomaly_data(1, n=3000)
    stream = NumpyStream(X, labels)
    fast = prequential_evaluation_anomaly(stream, ra.HalfSpaceTrees(stream.get_schema()), window_size=1000, store_predictions=True)
    slow = prequential_evaluation_anomaly(stream, ra.HalfSpaceTrees(stream.get_schema()), window_size=1000, store_predictions=True, optimise=False)
    np.testing.assert_array_equal(fast.predictions(), slow.predictions())
    assert fast.cumulative.auc() == slow.cumulative.auc() > 0.9
    assert (fast.predictions()[:250] == 0.5).all() and len(fast.windowed.auc()) == 3
    assert fast.cumulative.metrics_header() == ["instances", "auc"]
    other = prequential_evaluation_anomaly(stream, ra.HalfSpaceTrees(stream.get_schema(), random_seed=2), store_predictions=True)
    assert not np.array_equal(other.predictions(), fast.predictions())
    # The detector never sees the label: shuffled labels give the same scores.
    shuffled = NumpyStream(X, np.roll(labels, 7))
    again = prequential_evaluation_anomaly(shuffled, ra.HalfSpaceTrees(shuffled.get_schema()), store_predictions=True)
    np.testing.assert_array_equal(again.predictions(), fast.predictions())
    m = rs.HalfSpaceTrees(4, window_size=100, n_trees=5, max_depth=6)
    head = m.score_then_learn(X[:500])
    clone = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m.score_then_learn(X[500:900]), clone.score_then_learn(X[500:900]))
    assert head.shape == (500,) and rs.auc(np.array([0.1, 0.9]), np.array([0, 1], dtype=np.uint32)) == 1.0
    with pytest.raises(ValueError):
        rs.HalfSpaceTrees(4, max_depth=1)
    with pytest.raises(NotImplementedError):
        ra.HalfSpaceTrees(stream.get_schema(), CLI="-t 5")


def test_half_space_trees_against_capymoa(capymoa):
    """MOA's HSTrees differs from the paper in two ways, found by inspecting
    its trees: it counts the class attribute as a dimension (it can split on
    the true label of the instance it is scoring) and its tree construction
    leaks a bound between subtrees. Checks:

    1. our AUC function gives CapyMOA's AUC for the same scores;
    2. our detector, which never sees the label, against CapyMOA (means of
       3 seeds): AUC 0.964 vs 0.954 on "three" (+0.010) and 0.935 vs 0.973
       on "wide" (-0.038; CapyMOA's trees can split on the true label
       there). Tolerance: 0.05 below CapyMOA."""
    import importlib

    import fugaxml as rs

    ca = importlib.import_module("capymoa.anomaly")
    for kind in ("three", "wide"):
        theirs_auc, default_auc = [], []
        for seed in (1, 2, 3):
            X, labels = _anomaly_data(seed, kind=kind)
            stream = capymoa["stream"].NumpyStream(X, labels)
            res = capymoa["evaluation"].prequential_evaluation_anomaly(
                stream, ca.HalfSpaceTrees(stream.get_schema(), random_seed=seed), store_predictions=True
            )
            theirs = np.array(res.predictions(), dtype=float)
            l32 = labels.astype(np.uint32)
            assert rs.auc(theirs, l32) == pytest.approx(res.cumulative.auc(), abs=1e-12)
            default = rs.HalfSpaceTrees(X.shape[1], seed=seed).score_then_learn(X)
            theirs_auc.append(rs.auc(theirs, l32))
            default_auc.append(rs.auc(default, l32))
        print(kind, "auc capymoa", np.mean(theirs_auc), "ours", np.mean(default_auc))
        assert np.mean(default_auc) >= np.mean(theirs_auc) - 0.05
