"""Transforms, their composition with a learner, and streams that are read as they go."""
import pickle

import numpy as np
import pytest

from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.core import Instance, LabeledInstance, RegressionInstance
from fugaxml.evaluation import DelayedLabels, RegressionWindowedEvaluator, prequential_evaluation
from fugaxml.multilabel import BinaryRelevance, OnlineThresholds
from fugaxml.preprocessing import Chain, EntityFeatures, Imputer, OneHotEncoder, Pipeline, Select, StandardScaler, Union
from fugaxml.regressor import FIMTDD
from fugaxml.stream import CSVChunkStream, IterableStream, MultiLabelNumpyStream, MultiLabelSchema, NumpyStream, Schema

NAN = float("nan")


def same(a, b):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-12, atol=1e-12, equal_nan=True)


# -- B1: the transforms ------------------------------------------------------------------------------
def test_imputer_scaler_and_one_hot_against_numpy():
    schema = Schema(["a", "colour", "b"], ["no", "yes"], {"colour": ["red", "green", "blue"]})
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(5, 2, 300), rng.integers(0, 3, 300).astype(float), rng.normal(-1, 0.1, 300)])
    X[rng.random(300) < 0.1, 0] = np.nan
    X[rng.random(300) < 0.1, 1] = np.nan
    imputer, scaler, hot = Imputer(schema), StandardScaler(schema), OneHotEncoder(schema)
    assert imputer.schema is schema and scaler.schema is schema
    assert hot.schema.feature_names == ["a", "colour=red", "colour=green", "colour=blue", "b"] and not hot.schema.get_nominal_attributes()
    assert hot.schema.get_label_values() == ["no", "yes"]
    for i, x in enumerate(X):
        seen = X[: i + 1]
        known = seen[~np.isnan(seen[:, 0]), 0]
        colours = seen[~np.isnan(seen[:, 1]), 1].astype(int)
        mean = known.mean() if len(known) else 0.0
        mode = int(np.bincount(colours, minlength=3).argmax()) if len(colours) else 0
        expected = [mean if np.isnan(x[0]) else x[0], mode if np.isnan(x[1]) else x[1], x[2]]
        same(imputer.update(x), expected)
        sd = [known.std() if len(known) else 0.0, seen[:, 2].std()]
        scaled = scaler.update(x)
        same(scaled, [NAN if np.isnan(x[0]) else ((x[0] - mean) / sd[0] if sd[0] > 0 else 0.0), x[1],
                      (x[2] - seen[:, 2].mean()) / sd[1] if sd[1] > 0 else 0.0])
        same(scaler.transform(x), scaled)                            # nothing changes without update
        one = np.zeros(3) if np.isnan(x[1]) else np.eye(3)[int(x[1])]
        same(hot.update(x), [x[0], *one, x[2]])
    same(hot.transform([1.0, 7.0, 2.0]), [1.0, 0.0, 0.0, 0.0, 2.0])  # a category the schema does not have
    same(hot.transform([1.0, 1.5, 2.0]), [1.0, 0.0, 0.0, 0.0, 2.0])
    with pytest.raises(ValueError, match="shape mismatch"):
        scaler.update([1.0, 2.0])


def test_select_and_union():
    schema = Schema(["a", "colour", "b"], ["no", "yes"], {"colour": ["red", "green"]})
    select = Select(schema, ["b", "colour"])
    assert select.schema.feature_names == ["b", "colour"] and select.schema.get_nominal_attributes() == {"colour": ["red", "green"]}
    same(select.update([1.0, 0.0, 3.0]), [3.0, 0.0])
    union = Union(schema, lambda s: Select(s, ["a"]), lambda s: Chain(s, lambda t: Select(t, ["colour", "b"]), OneHotEncoder))
    same(union.update([4.0, 1.0, 9.0]), [4.0, 0.0, 1.0, 9.0])
    assert union.schema.feature_names == ["a", "colour=red", "colour=green", "b"]
    with pytest.raises(ValueError, match="unique"):
        Union(schema, StandardScaler, Imputer)
    with pytest.raises(ValueError, match="not in the schema"):
        Select(schema, ["c"])


# -- B2: features from the past of each entity ---------------------------------------------------------
MACHINES = Schema(["machine", "t", "temperature", "pressure"], None)


def features(**options):
    defaults = dict(values=["temperature", "pressure"], entity="machine", time="t", lags=[1, 3], differences=[1], windows=[4], ewma=[0.3],
                    elapsed=True)
    return EntityFeatures(MACHINES, **{**defaults, **options})


def readings(n=600, machines=2, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.integers(0, machines, n), np.cumsum(rng.random(n)), rng.normal(70, 5, n), rng.normal(3, 1, n)])


def test_entity_features_against_a_reference_and_two_interleaved_machines():
    rows = readings()
    together = features()
    assert together.schema.feature_names == ["machine", "t", "temperature", "pressure", "temperature_lag1", "temperature_lag3",
                                             "temperature_diff1", "temperature_mean4", "temperature_ewma0.3", "pressure_lag1", "pressure_lag3",
                                             "pressure_diff1", "pressure_mean4", "pressure_ewma0.3", "t_elapsed"]
    mixed = [together.update(row) for row in rows]
    for machine in (0, 1):
        own, alone, ewma = rows[rows[:, 0] == machine], features(), None
        for i, (row, out) in enumerate(zip(own, [m for m, r in zip(mixed, rows) if r[0] == machine])):
            same(alone.update(row), out)                             # the separate run of this machine
            expected = list(row)
            ewma = row[2:4] if ewma is None else 0.3 * row[2:4] + 0.7 * ewma
            for c in (2, 3):
                lag = lambda k: own[i - k, c] if i >= k else NAN  # noqa: E731
                expected += [lag(1), lag(3), row[c] - lag(1), own[max(0, i - 3): i + 1, c].mean(), ewma[c - 2]]
            expected.append(row[1] - own[i - 1, 1] if i else NAN)
            same(out, expected)
    assert together.entities == 2 and together.late_readings == together.evicted == together.expired == 0


def test_entity_limits_old_readings_and_pickle():
    limited = features(max_entities=3)
    for row in readings(400, machines=10, seed=1):
        limited.update(row)
    assert limited.entities == 3 and limited.evicted > 0

    late = features()
    late.update([1, 10.0, 70.0, 3.0])
    late.update([1, 12.0, 71.0, 3.0])
    preview = late.transform([1, 13.0, 72.0, 3.0])
    old = late.update([1, 11.0, 99.0, 9.0])                          # older than the last reading of machine 1
    assert late.late_readings == 1 and np.isnan(old[4:]).all() and list(old[:4]) == [1, 11.0, 99.0, 9.0]
    same(late.transform([1, 13.0, 72.0, 3.0]), preview)              # the old reading changed nothing
    restored = pickle.loads(pickle.dumps(late))
    same(restored.update([1, 13.0, 72.0, 3.0]), preview)
    assert restored.schema.feature_names == late.schema.feature_names and restored.late_readings == 1
    with pytest.raises(ValueError, match="older than the last"):
        strict = features(late="error")
        strict.update([1, 5.0, 1.0, 1.0])
        strict.update([1, 4.0, 1.0, 1.0])

    idle = features(max_idle=5.0)
    idle.update([1, 0.0, 70.0, 3.0])
    assert not np.isnan(idle.update([1, 5.0, 71.0, 3.0])[4])
    assert np.isnan(idle.update([1, 10.5, 72.0, 3.0])[4]) and idle.expired == 1, "5.5 without a reading: it starts again"
    for bad in (dict(lags=[0]), dict(ewma=[1.5]), dict(time=None), dict(max_entities=0), dict(values=["speed"]), dict(late="drop")):
        with pytest.raises(ValueError):
            features(**bad)


# -- the pipeline --------------------------------------------------------------------------------------
class Records:
    """A learner that records what it is given and predicts the sign of the first value."""

    def __init__(self, schema):
        self.schema, self.predicted, self.trained = schema, [], []

    def predict(self, instance):
        self.predicted.append(np.array(instance.x))
        return int(instance.x[0] > 0)

    def train(self, instance):
        assert instance.schema is self.schema
        self.trained.append((np.array(instance.x), instance.y_index))


def test_the_pipeline_updates_once_per_event_and_trains_on_the_original_representation():
    schema = Schema(["a", "b"], ["no", "yes"])
    rng = np.random.default_rng(0)
    X = rng.normal(3, 2, size=(40, 2))
    y = (X[:, 0] > 3).astype(int)

    reference = StandardScaler(schema)
    expected = [reference.update(x) for x in X]                      # each event seen once, in order

    session = DelayedLabels(Pipeline(schema, StandardScaler, Records), schema)
    for i, x in enumerate(X):
        assert session.predict(i, Instance.from_array(schema, x)) == int(expected[i][0] > 0)
    for i in reversed(range(len(X))):                                # labels arrive in the opposite order
        assert session.label(i, y[i])
    learner = session.learner.learner
    same(learner.predicted, expected)
    same([z for z, _ in learner.trained], expected[::-1])            # the representation of the time, not a new one
    assert [label for _, label in learner.trained] == list(y[::-1])
    same(reference.transform(X[0]), session.learner.transform(Instance.from_array(schema, X[0])).x)   # state moved once per event

    # a plain loop, predict then train on the same object: also once per event
    plain = Pipeline(schema, StandardScaler, Records)
    for x, label in zip(X, y):
        instance = LabeledInstance.from_array(schema, x, label)
        plain.predict(instance)
        plain.train(instance)
    same([z for z, _ in plain.learner.trained], expected)
    # train without predict (a warm-up): the event is still seen once
    warm = Pipeline(schema, StandardScaler, Records)
    for x, label in zip(X, y):
        warm.train(LabeledInstance.from_array(schema, x, label))
    same([z for z, _ in warm.learner.trained], expected)


def test_changing_future_labels_leaves_past_predictions_intact():
    rows = readings(500, machines=3, seed=2)
    target = rows[:, 2] + 2 * rows[:, 3]
    stream = NumpyStream(rows, target, target_type="numeric", feature_names=MACHINES.feature_names)

    def run(y):
        stream = NumpyStream(rows, y, target_type="numeric", feature_names=MACHINES.feature_names)
        model = Pipeline(stream.get_schema(), lambda s: features(), Imputer, StandardScaler, FIMTDD)
        return prequential_evaluation(stream, model, store_predictions=True, batch_size=1).predictions()

    changed = target.copy()
    changed[300:] = -1000.0
    first, second = run(target), run(changed)
    same(first[:301], second[:301])                                  # instance 300 is predicted before its own label is learned
    assert not np.allclose(first[301:], second[301:])
    assert stream.get_schema().is_regression()


def test_a_pipeline_in_blocks_and_with_learners_that_have_their_own_context():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3)) * [1, 10, 100]
    Y = np.stack([X[:, 0] > 0, X[:, 1] > 12], axis=1).astype(int)
    schema = MultiLabelNumpyStream(X, Y).get_schema()
    build = lambda: Pipeline(schema, StandardScaler, lambda s: OnlineThresholds(BinaryRelevance(s, NaiveBayes)))  # noqa: E731
    assert isinstance(build().output_schema, MultiLabelSchema)

    for batch_size in (1, 7):
        model, by_hand = build(), build()
        result = prequential_evaluation(MultiLabelNumpyStream(X, Y), model, batch_size=batch_size, store_predictions=True)
        instances, predictions = list(MultiLabelNumpyStream(X, Y)), []
        for start in range(0, len(instances), batch_size):
            block = instances[start:start + batch_size]
            made = [by_hand.predict_with_context(instance) for instance in block]
            for instance, (prediction, context) in zip(block, made):
                predictions.append(prediction)
                by_hand.train(instance, context=context)
        np.testing.assert_array_equal(result.predictions(), np.stack(predictions))
        same(model.learner.thresholds, by_hand.learner.thresholds)
    assert pickle.loads(pickle.dumps(model)).learner.thresholds.tolist() == model.learner.thresholds.tolist()

    # a classifier of the library behind transforms learns what it learns on the transformed data
    labels = (X[:, 0] + X[:, 2] / 100 > 0).astype(int)
    scaler, Z = StandardScaler(NumpyStream(X, labels).get_schema()), []
    for x in X:
        Z.append(scaler.update(x))
    direct = prequential_evaluation(NumpyStream(np.array(Z), labels), HoeffdingTree(NumpyStream(X, labels).get_schema()), optimise=False)
    piped = prequential_evaluation(NumpyStream(X, labels), Pipeline(NumpyStream(X, labels).get_schema(), StandardScaler, HoeffdingTree))
    assert piped.cumulative.accuracy() == direct.cumulative.accuracy() > 80
    assert str(Pipeline(schema, Imputer, StandardScaler, lambda s: BinaryRelevance(s, NaiveBayes))).startswith("Pipeline(Imputer, StandardScaler, ")
    with pytest.raises(ValueError):
        Pipeline(schema)


# -- B3: streams that are read as they go ---------------------------------------------------------------
def test_a_source_that_cannot_restart_is_read_once():
    schema = Schema(["a", "b"], ["no", "yes"])
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = (X[:, 0] > 0).astype(int)
    read = []

    def source():
        for x, label in zip(X, y):
            read.append(1)
            yield x, ("yes" if label else "no")                      # labels by name, encoded by the schema

    stream = IterableStream(schema, source())
    result = prequential_evaluation(stream, NaiveBayes(schema), max_instances=200, window_size=50)   # restart before reading: harmless
    assert result.cumulative.get_instances_seen() == 200 and len(read) == 200, "nothing is read ahead"
    reference = prequential_evaluation(NumpyStream(X[:200], y[:200]), NaiveBayes(schema), window_size=50, optimise=False)
    assert result.cumulative.accuracy() == reference.cumulative.accuracy()
    with pytest.raises(ValueError, match="cannot restart"):
        stream.restart()
    rest = prequential_evaluation(stream, NaiveBayes(schema), restart_stream=False)
    assert rest.cumulative.get_instances_seen() == 300 and not stream.has_more_instances()

    again = IterableStream(schema, [(X[:250], y[:250]), (X[250:], y[250:])])      # chunks, in a list: it can restart
    assert sum(1 for _ in again) == 500
    again.restart()
    first = again.next_instance()
    assert isinstance(first, LabeledInstance) and first.y_index == y[0] and list(first.x) == list(X[0])
    for bad in [[(X[0], 2)], [(X[0], "maybe")], [(X[0, :1], 0)], [(X[:3], y[:2])]]:
        with pytest.raises(ValueError):
            IterableStream(schema, bad).next_instance()
    numbers = IterableStream(Schema(["a", "b"], None), ((x, x.sum()) for x in X))
    assert isinstance(numbers.next_instance(), RegressionInstance)


def test_csv_in_chunks_with_a_declared_schema(tmp_path):
    rng = np.random.default_rng(0)
    n = 1000
    size, colour = rng.normal(10, 3, n), rng.choice(["red", "green", "blue"], n)
    label = np.where(np.arange(n) < 400, "ok", np.where(size > 10, "fail", "ok"))     # the first 400 rows hold one class
    path = tmp_path / "readings.csv"
    lines = ["id,size,colour,state"] + [f"{i},{s:.6f},{c},{l}" for i, (s, c, l) in enumerate(zip(size, colour, label))]
    lines[11] = "10,,purple,ok"                                      # a missing number and a colour the schema does not have
    path.write_text("\n".join(lines) + "\n")
    schema = Schema(["size", "colour"], ["ok", "fail"], {"colour": ["red", "green", "blue"]}, target_name="state")

    stream = CSVChunkStream(path, schema, chunk_size=128)            # 1000 is not a multiple of 128: the last chunk is shorter
    rows = list(stream)
    assert len(rows) == n and not stream.has_more_instances()
    assert all(row.y_index == (0 if l == "ok" else 1) for row, l in zip(rows, label)), "the same encoding in every chunk"
    assert {row.y_index for row in rows[:384]} == {0}, "three whole chunks with one class"
    assert np.isnan(rows[10].x).all() and rows[12].x[1] == ["red", "green", "blue"].index(colour[12])
    same([row.x[0] for row in rows[11:]], np.round(size[11:], 6))
    stream.restart()
    assert stream.next_instance().x[0] == rows[0].x[0]

    stream.restart()
    result = prequential_evaluation(stream, Pipeline(schema, Imputer, OneHotEncoder, NaiveBayes), window_size=100)
    in_memory = IterableStream(schema, [(np.stack([row.x for row in rows]), [row.y_index for row in rows])])
    assert result.cumulative.accuracy() == prequential_evaluation(in_memory, Pipeline(schema, Imputer, OneHotEncoder, NaiveBayes)).cumulative.accuracy()
    assert result.cumulative.accuracy() > 70 and len(result.windowed.result_windows) == 10

    with pytest.raises(ValueError, match="purple"):
        list(CSVChunkStream(path, schema, unknown="error"))
    with pytest.raises(ValueError, match="no column `weight`"):
        CSVChunkStream(path, Schema(["weight"], ["ok", "fail"], target_name="state"))
    with pytest.raises(ValueError, match="not in the schema"):
        list(CSVChunkStream(path, Schema(["size"], ["ok", "broken"], target_name="state")))
    numbers = CSVChunkStream(path, Schema(["id"], None, target_name="size"), chunk_size=5)
    regression = [numbers.next_instance() for _ in range(10)]
    assert isinstance(regression[3], RegressionInstance) and regression[3].y_value == round(size[3], 6) and regression[3].x[0] == 3
    with pytest.raises(ValueError, match="line 12: missing target"):
        numbers.next_instance()                                      # row 10 has no size


def test_parquet_batches_as_a_stream(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as parquet

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] > 0).astype(int)
    parquet.write_table(pyarrow.table({"a": X[:, 0], "b": X[:, 1], "target": y}), tmp_path / "data.parquet")
    schema = Schema(["a", "b"], ["no", "yes"])

    def batches():
        for batch in parquet.ParquetFile(tmp_path / "data.parquet").iter_batches(batch_size=64):
            yield np.column_stack([batch.column("a").to_numpy(), batch.column("b").to_numpy()]), batch.column("target").to_numpy()

    rows = list(IterableStream(schema, batches()))
    assert len(rows) == 300 and [row.y_index for row in rows] == list(y)


# -- B4: regression without keeping every prediction ----------------------------------------------------
def test_regression_metrics_are_emitted_as_they_are_computed_and_retention_is_a_choice():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2_350, 3))
    y = X @ [1.0, -2.0, 0.5] + rng.normal(0, 0.1, 2_350)
    schema = NumpyStream(X, y, target_type="numeric").get_schema()
    emitted, read = [], []

    def source():
        for row, value in zip(X, y):
            read.append(1)
            yield row, value

    def on_window(metrics):
        emitted.append((len(read), metrics))                         # how much of the source had been read when it was called

    result = prequential_evaluation(IterableStream(schema, source()), FIMTDD(schema), window_size=500, on_window=on_window, max_windows=2)
    assert [at for at, _ in emitted] == [500, 1000, 1500, 2000, 2350], "each window as soon as it closes, and the shorter last one"
    assert result.predictions() is None and result.ground_truth_y() is None, "nothing is kept unless asked for"
    assert len(result.windowed.result_windows) == 2 and len(result.cumulative.result_windows) == 2

    reference = prequential_evaluation(NumpyStream(X, y, target_type="numeric"), FIMTDD(schema), window_size=500, store_predictions=True)
    assert len(reference.predictions()) == 2_350 and len(reference.windowed.result_windows) == 5
    for (_, metrics), row in zip(emitted, reference.windowed.result_windows):
        same(list(metrics.values()), row)                            # the same numbers as the route that runs in the core
    same(result.cumulative.metrics(), reference.cumulative.metrics())
    after = []
    prequential_evaluation(NumpyStream(X, y, target_type="numeric"), FIMTDD(schema), window_size=500, on_window=after.append)
    assert [m["mae"] for m in after] == [m["mae"] for _, m in emitted]

    stored = prequential_evaluation(IterableStream(schema, list(zip(X, y))), FIMTDD(schema), window_size=500, store_predictions=True, store_y=True)
    same(stored.predictions(), reference.predictions())
    same(stored.ground_truth_y(), y)
    evaluator = RegressionWindowedEvaluator(schema, window_size=10, max_windows=3)
    for value in y[:100]:
        evaluator.update(value, 0.0)
    assert len(evaluator.result_windows) == 3 and len(evaluator.mae()) == 3
    for bad in (dict(on_window=print, window_size=None), dict(max_windows=0)):
        with pytest.raises(ValueError):
            prequential_evaluation(NumpyStream(X, y, target_type="numeric"), FIMTDD(schema), **bad)


def test_window_emission_for_classification_and_multilabel():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(450, 2))
    y = (X[:, 0] > 0).astype(int)
    stream = NumpyStream(X, y)
    for optimise in (True, False):
        rows = []
        result = prequential_evaluation(stream, NaiveBayes(stream.get_schema()), window_size=100, on_window=rows.append, max_windows=3,
                                        optimise=optimise)
        assert [row["instances"] for row in rows] == [100.0, 200.0, 300.0, 400.0, 450.0]
        assert [row[0] for row in result.windowed.result_windows] == [300.0, 400.0, 450.0]
    labels = MultiLabelNumpyStream(X, np.stack([y, 1 - y], axis=1))
    rows = []
    prequential_evaluation(labels, BinaryRelevance(labels.get_schema(), NaiveBayes), window_size=200, on_window=rows.append)
    assert [row["instances"] for row in rows] == [200.0, 400.0, 450.0]
