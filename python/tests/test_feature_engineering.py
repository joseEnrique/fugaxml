"""Robust and min-max scaling, rolling variance and quantiles, feature hashing, feature selection, unknown categories."""
import pickle

import numpy as np
import pytest

from fugaxml.classifier import KNN, HoeffdingTree
from fugaxml.core import Instance
from fugaxml.evaluation import DelayedLabels, prequential_evaluation
from fugaxml.preprocessing import (FeatureHasher, Imputer, MinMaxScaler, OneHotEncoder, Pipeline, RobustScaler, RollingQuantiles,
                                   RollingVariance, SelectKBest, StandardScaler, VarianceThreshold)
from fugaxml.stream import NumpyStream, Schema

SCHEMA = Schema(list("abcd"), ["0", "1"])


def data(n=500):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4)) * [1, 10, 100, 0.1]
    X[rng.random(X.shape) < 0.05] = np.nan
    return X, rng


def last(column, i, k):
    """The last `k` values of a column up to row `i`, without the missing ones."""
    values = column[: i + 1]
    return values[~np.isnan(values)][-k:]


def test_robust_scaler_is_the_median_and_quartiles_of_the_window():
    X, _ = data()
    scaler = RobustScaler(SCHEMA, window_size=100)
    out = np.array([scaler.update(x) for x in X])
    for i in (0, 150, 499):
        for c in range(4):
            if np.isnan(X[i, c]):
                assert np.isnan(out[i, c])
                continue
            window = last(X[:, c], i, 100)
            scale = np.quantile(window, 0.75) - np.quantile(window, 0.25)
            assert out[i, c] == pytest.approx((X[i, c] - np.median(window)) / (scale or 1.0), abs=1e-12)
    assert np.array_equal(scaler.transform(X[3]), scaler.transform(X[3]), equal_nan=True), "transform changes nothing"
    wide = RobustScaler(SCHEMA, window_size=100, quantile_range=(0.1, 0.9))
    [wide.update(x) for x in X]
    window = last(X[:, 0], 499, 100)
    assert wide.transform(np.array([1.0, 0, 0, 0]))[0] == pytest.approx((1 - np.median(window)) / (np.quantile(window, 0.9) - np.quantile(window, 0.1)))
    # One huge value does not move the scale, as it would for the standard scaler.
    robust, standard = RobustScaler(SCHEMA), StandardScaler(SCHEMA)
    for x in np.nan_to_num(X):
        robust.update(x), standard.update(x)
    before = robust.transform(np.ones(4))[0], standard.transform(np.ones(4))[0]
    outlier = np.array([1e6, 0, 0, 0])
    robust.update(outlier), standard.update(outlier)
    assert abs(robust.transform(np.ones(4))[0] - before[0]) < 0.01 < abs(standard.transform(np.ones(4))[0] - before[1])
    with pytest.raises(ValueError):
        RobustScaler(SCHEMA, window_size=0)
    with pytest.raises(ValueError):
        RobustScaler(SCHEMA, quantile_range=(0.8, 0.2))


def test_min_max_scaler_over_everything_and_over_a_window():
    X, _ = data()
    whole, windowed = MinMaxScaler(SCHEMA), MinMaxScaler(SCHEMA, window_size=50)
    a, b = np.array([whole.update(x) for x in X]), np.array([windowed.update(x) for x in X])
    for i in (0, 60, 499):
        for c in range(4):
            if np.isnan(X[i, c]):
                continue
            seen, recent = last(X[:, c], i, i + 1), last(X[:, c], i, 50)
            assert a[i, c] == pytest.approx((X[i, c] - seen.min()) / (np.ptp(seen) or np.inf))
            assert b[i, c] == pytest.approx((X[i, c] - recent.min()) / (np.ptp(recent) or np.inf))
    assert np.nanmin(a) == 0 and np.nanmax(a) == 1
    nominal = Schema(["v", "kind"], ["0", "1"], {"kind": ["x", "y", "z"]})
    scaler = MinMaxScaler(nominal)
    scaler.update(np.array([5.0, 2.0]))
    assert scaler.update(np.array([15.0, 2.0])).tolist() == [1.0, 2.0], "nominal columns pass unchanged"


def test_rolling_variance_and_quantiles_are_those_of_the_window():
    X, _ = data()
    variance, quantiles = RollingVariance(SCHEMA, ["a", "c"], 30), RollingQuantiles(SCHEMA, ["b"], 30, (0.1, 0.5))
    assert variance.schema.feature_names == ["a", "b", "c", "d", "a_var_30", "c_var_30"]
    assert quantiles.schema.feature_names == ["a", "b", "c", "d", "b_q0.1_30", "b_q0.5_30"]
    v, q = np.array([variance.update(x) for x in X]), np.array([quantiles.update(x) for x in X])
    assert np.array_equal(v[:, :4], X, equal_nan=True) and np.array_equal(q[:, :4], X, equal_nan=True)
    for i in (0, 10, 200, 499):
        assert v[i, 4:] == pytest.approx([last(X[:, c], i, 30).var() for c in (0, 2)], rel=1e-9, abs=1e-9)
        assert q[i, 4:] == pytest.approx(np.quantile(last(X[:, 1], i, 30), [0.1, 0.5]))
    fresh = RollingQuantiles(SCHEMA, ["a"], 5)
    assert np.isnan(fresh.transform(X[0])[4:]).all(), "nothing seen yet"
    copy = pickle.loads(pickle.dumps(quantiles))
    assert np.array_equal(copy.update(X[0]), quantiles.update(X[0]), equal_nan=True)
    with pytest.raises(ValueError, match="not in the schema"):
        RollingVariance(SCHEMA, ["z"], 5)


def test_feature_hasher_is_scikit_learns():
    sklearn = pytest.importorskip("sklearn.feature_extraction")
    schema = Schema(["num", "colour", "size"], ["0", "1"], {"colour": ["red", "green", "blue"], "size": ["s", "m", "l"]})
    rng = np.random.default_rng(0)
    for alternate in (True, False):
        hasher, theirs = FeatureHasher(schema, 16, alternate), sklearn.FeatureHasher(16, alternate_sign=alternate)
        assert hasher.schema.feature_names == [f"hash_{i}" for i in range(16)]
        for _ in range(100):
            x = np.array([rng.normal(), rng.integers(3), rng.integers(3)])
            record = {"num": x[0], "colour": ["red", "green", "blue"][int(x[1])], "size": "sml"[int(x[2])]}
            reference = theirs.transform([record]).toarray()[0]
            assert np.allclose(hasher.update(x), reference) and np.allclose(hasher.transform_record(record), reference)
        for _ in range(500):  # any names and values, never seen before
            record = {f"w{rng.integers(10**6)}": f"v{rng.integers(10**6)}", f"n{rng.integers(10**6)}": 2.5}
            assert np.allclose(hasher.transform_record(record), theirs.transform([record]).toarray()[0])
    assert not hasher.update(np.array([np.nan, 7.0, np.nan])).any(), "missing values and undeclared categories add nothing"
    assert not hasher.transform_record({"a": None, "b": float("nan")}).any()
    stream = NumpyStream(rng.normal(size=(600, 6)), rng.integers(2, size=600))
    model = Pipeline(stream.get_schema(), lambda s: FeatureHasher(s, 4), HoeffdingTree)
    assert model.output_schema.get_num_attributes() == 4
    prequential_evaluation(stream, model)


def test_unknown_categories_are_missing_values_for_every_transform():
    schema = Schema(["v", "kind"], ["0", "1"], {"kind": ["x", "y", "z"]})
    imputer = Imputer(schema)
    for kind in (1.0, 1.0, 2.0):
        imputer.update(np.array([1.0, kind]))
    for strange in (np.nan, 7.0, -1.0, 1.5):
        assert imputer.transform(np.array([1.0, strange])).tolist() == [1.0, 1.0], "replaced by the most frequent category"
    assert OneHotEncoder(schema).transform(np.array([1.0, 7.0])).tolist() == [1.0, 0.0, 0.0, 0.0]
    assert not FeatureHasher(schema, 8).transform(np.array([np.nan, 7.0])).any()
    # In front of a learner that refuses an undeclared category, the imputer makes the pipeline take it.
    tree, model = HoeffdingTree(schema), Pipeline(schema, Imputer, HoeffdingTree)
    from fugaxml.core import LabeledInstance
    with pytest.raises(ValueError):
        tree.train(LabeledInstance(schema, np.array([1.0, 7.0]), 0))
    model.train(LabeledInstance(schema, np.array([1.0, 7.0]), 0))


def test_feature_selection_scores_are_scikit_learns():
    selection = pytest.importorskip("sklearn.feature_selection")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 6))
    y = rng.integers(3, size=2000)
    X[:, 1] += y
    X[:, 4] += 0.3 * y
    schema = Schema(list("abcdef"), ["0", "1", "2"])
    best = SelectKBest(schema, 2)
    assert best.selected == list("abcdef") and best.update(X[0]).tolist() == X[0].tolist(), "everything passes until the first label"
    for x, target in zip(X, y):
        best.learn_target(x, target)
    assert np.allclose(list(best.scores.values()), selection.f_classif(X, y)[0]) and best.selected == ["b", "e"]
    assert np.array_equal(best.transform(X[0]), [np.nan, X[0, 1], np.nan, np.nan, X[0, 4], np.nan], equal_nan=True), "the width does not change"

    target = 2 * X[:, 2] + rng.normal(size=2000)
    regression = SelectKBest(Schema(list("abcdef"), None), 1)
    for x, value in zip(X, target):
        regression.learn_target(x, value)
    assert np.allclose(list(regression.scores.values()), selection.r_regression(X, target) ** 2) and regression.selected == ["c"]

    X[:, 3] *= 0.1
    threshold = VarianceThreshold(schema, 0.5)
    for x in X:
        threshold.update(x)
    assert np.allclose(list(threshold.scores.values()), X.var(axis=0)) and threshold.selected == list("abcef")
    assert np.array_equal(threshold.transform(np.ones(6)), [1, 1, 1, np.nan, 1, 1], equal_nan=True)

    mixed = Schema(["v", "kind", "w"], ["0", "1"], {"kind": ["x", "y"]})
    one = SelectKBest(mixed, 1)
    for i in range(200):
        one.learn_target(np.array([float(i % 2), float(i % 2), rng.normal()]), i % 2)
    assert one.selected == ["v", "kind"] and list(one.scores) == ["v", "w"], "nominal columns pass and are not scored"
    assert pickle.loads(pickle.dumps(one)).selected == ["v", "kind"]
    with pytest.raises(ValueError):
        SelectKBest(schema, 0)


def test_selection_learns_from_the_labels_of_a_pipeline_also_when_they_are_late():
    rng = np.random.default_rng(1)
    n = 3000
    y = rng.integers(2, size=n)
    X = rng.normal(size=(n, 30))
    X[:, 3] += 1.5 * y
    X[:, 7] -= 1.5 * y
    stream = NumpyStream(X, y)
    schema = stream.get_schema()

    def knn(s):
        return KNN(s, k=5, window_size=500)

    plain = prequential_evaluation(stream, knn(schema)).cumulative.accuracy()
    stream.restart()
    model = Pipeline(schema, StandardScaler, lambda s: SelectKBest(s, 2), knn)
    selected = prequential_evaluation(stream, model).cumulative.accuracy()
    selector = model.transforms[1]
    assert selector.selected == ["attrib_3", "attrib_7"]
    assert selected > plain + 3, "28 columns of noise hurt a nearest-neighbour learner"

    # The scores are those of the values each instance had when it was seen, whenever its label comes.
    direct = SelectKBest(schema, 2)
    scaler = StandardScaler(schema)
    for x, target in zip(X, y):
        direct.learn_target(scaler.update(x), target)
    assert np.allclose(list(selector.scores.values()), list(direct.scores.values()))

    late = Pipeline(schema, StandardScaler, lambda s: SelectKBest(s, 2), knn)
    session = DelayedLabels(late, schema)
    for i, x in enumerate(X[:600]):
        session.predict(i, Instance(schema, x))
        if i >= 50:
            session.label(i - 50, int(y[i - 50]))
    reference = SelectKBest(schema, 2)
    scaler = StandardScaler(schema)
    seen = [scaler.update(x) for x in X[:600]]
    for i in range(550):
        reference.learn_target(seen[i], y[i])
    assert np.allclose(list(late.transforms[1].scores.values()), list(reference.scores.values()))
