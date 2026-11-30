"""WeightedkNN, SAMkNN and CSMOTE: behaviour and comparison with CapyMOA.

Every number quoted in a docstring or next to a tolerance was measured with
these same streams (see REPORT.md of the `knn` work copy).
"""
import importlib
import pickle

import numpy as np
import pytest

import fugaxml as rs
import fugaxml.classifier as rc
import fugaxml.evaluation as re_
import fugaxml.stream as rst


@pytest.fixture(scope="module")
def capymoa():
    """The real CapyMOA modules, or skip."""
    try:
        mods = {name: importlib.import_module(f"capymoa.{name}") for name in ("stream", "classifier", "evaluation")}
        return mods
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


def make_xy(n=3000, seed=0, k=3, nf=4):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, nf)) * 2
    y = rng.integers(0, k, size=n)
    return centers[y] + rng.normal(size=(n, nf)), y


def predictions(stream, learner, n=None):
    out = []
    while stream.has_more_instances() and (n is None or len(out) < n):
        inst = stream.next_instance()
        p = learner.predict(inst)
        out.append(0 if p is None else p)
        learner.train(inst)
    return np.array(out)


def write_mixed_arff(path, n=1500, seed=4, missing=0.05, classes=("a", "b", "c")):
    """Two numeric features (one with a large scale), one nominal, missing values."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, len(classes), n)
    a = rng.normal(size=n) + y
    b = (rng.normal(size=n) - y) * 30
    c = (y + rng.integers(0, 2, n)) % 3
    with open(path, "w") as f:
        f.write("@relation mixed\n@attribute a numeric\n@attribute b numeric\n@attribute c {x,y,z}\n")
        f.write("@attribute class {%s}\n@data\n" % ",".join(classes))
        for i in range(n):
            cells = [f"{a[i]:.4f}", f"{b[i]:.3f}", "xyz"[c[i]]]
            for j in range(3):
                if rng.random() < missing:
                    cells[j] = "?"
            f.write(",".join(cells) + "," + classes[y[i]] + "\n")


# ------------------------------------------------------------------ WeightedkNN
def test_weighted_knn_votes_are_age_weights_of_unscaled_neighbours():
    """Hand-made case: with k=2 the two nearest (raw Euclidean) instances are
    the first two; they weigh 1 and 4/3 in a window of four."""
    m = rs.WeightedKNN(2, 2, k=2, limit=10)
    assert m.vote_one(np.array([0.0, 0.0])) is None
    for x, y in (([0.0, 0.0], 0), ([1.0, 0.0], 1), ([0.0, 50.0], 0), ([0.0, 60.0], 0)):
        m.learn_one(np.array(x), y)
    votes = m.vote_one(np.array([0.4, 0.0]))
    np.testing.assert_allclose(votes, [1.0 / (1.0 + 4.0 / 3.0), (4.0 / 3.0) / (1.0 + 4.0 / 3.0)], rtol=1e-12)
    with pytest.raises(ValueError):
        rs.WeightedKNN(2, 2, k=0)
    with pytest.raises(ValueError):
        rs.WeightedKNN(2, 2, limit=0)


def test_weighted_knn_is_identical_to_capymoa(capymoa, tmp_path):
    """Deterministic: identical predictions. Measured agreement 1.0 on these
    three streams and on 20 000 instances of each of the six benchmark data
    sets (the plain `KNN(weighted=True)` only reached 0.72-0.997 there)."""
    X, y = make_xy(4000, seed=8, k=3, nf=5)
    X[:, 2] *= 100.0  # no feature scaling in WeightedkNN: this feature dominates
    Xm = X.copy()
    Xm[np.random.default_rng(1).random(X.shape) < 0.05] = np.nan
    arff = tmp_path / "mixed.arff"
    write_mixed_arff(arff)
    cases = [
        ("numeric", lambda mod: mod.NumpyStream(X, y), {}),
        ("numeric k=3", lambda mod: mod.NumpyStream(X, y), {"k": 3, "limit": 150}),
        ("missing", lambda mod: mod.NumpyStream(Xm, y), {"k": 5, "limit": 300}),
        ("nominal+missing", lambda mod: mod.stream_from_file(str(arff)), {"k": 4, "limit": 200}),
    ]
    for name, make, kw in cases:
        theirs_stream, ours_stream = make(capymoa["stream"]), make(rst)
        theirs = predictions(theirs_stream, capymoa["classifier"].WeightedkNN(theirs_stream.get_schema(), **kw))
        ours = predictions(ours_stream, rc.WeightedkNN(ours_stream.get_schema(), **kw))
        assert len(ours) == len(theirs) > 1000
        agreement = (ours == theirs).mean()
        print("WeightedkNN", name, agreement)
        assert agreement == 1.0, (name, agreement)


def test_weighted_knn_wrapper_fast_path_and_persistence(tmp_path):
    X, y = make_xy(1500, seed=3)
    learner = rc.WeightedkNN(rst.NumpyStream(X, y).get_schema(), k=5, limit=200)
    res = re_.prequential_evaluation(rst.NumpyStream(X, y), learner, store_predictions=True)
    one_by_one = predictions(rst.NumpyStream(X, y), rc.WeightedkNN(rst.NumpyStream(X, y).get_schema(), k=5, limit=200))
    np.testing.assert_array_equal(np.array([0 if p is None else p for p in res.predictions()]), one_by_one)
    assert res.cumulative.accuracy() > 80
    clone = rs.from_bytes(learner.native.to_bytes())
    assert type(clone).__name__ == "WeightedKNN"
    np.testing.assert_array_equal(clone.predict(X[:50]), learner.native.predict(X[:50]))
    assert pickle.loads(pickle.dumps(learner.native)).predict(X[:5]).tolist() == learner.native.predict(X[:5]).tolist()


# ------------------------------------------------------------------ SAMkNN
def drift_xy(n=1600, seed=2, nf=3, k=3, decimals=2):
    """Clusters whose labels rotate half-way (abrupt drift) plus 10 % label noise."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, nf)).round(decimals)
    centers = rng.random((k, nf))
    y = np.argmin(((X[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
    y[n // 2:] = (y[n // 2:] + 1) % k
    flip = rng.random(n) < 0.1
    y[flip] = rng.integers(0, k, flip.sum())
    return X, y


def test_samknn_parameters_and_memories():
    X, y = drift_xy(3000)
    schema = rst.NumpyStream(X, y).get_schema()
    for bad in ({"k": 0}, {"min_stm_size": 5}, {"relative_ltm_size": 1.0}, {"limit": 1}):
        with pytest.raises(ValueError):
            rc.SAMkNN(schema, **bad)
    learner = rc.SAMkNN(schema, k=3, limit=300, min_stm_size=10)
    res = re_.prequential_evaluation(rst.NumpyStream(X, y), learner)
    native = learner.native
    assert 0 < native.stm_size and 0 < native.ltm_size and native.stm_size + native.ltm_size <= 300
    assert len(native.stm()[1]) == native.stm_size and len(native.ltm()[0]) == native.ltm_size
    assert max(native.history_sums) <= native.stm_size
    assert res.cumulative.accuracy() > 70
    clone = rs.from_bytes(native.to_bytes())
    assert type(clone).__name__ == "SAMkNN" and clone.stm() == native.stm() and clone.ltm() == native.ltm()
    # Same seed, same result; the seed only matters once the LTM is compressed.
    again = rc.SAMkNN(schema, k=3, limit=300, min_stm_size=10)
    re_.prequential_evaluation(rst.NumpyStream(X, y), again)
    assert again.native.ltm() == native.ltm()


@pytest.mark.parametrize("recalculate,decimals", [(False, 2), (False, 1), (True, 2)])
def test_samknn_equal_or_better_than_capymoa(capymoa, recalculate, decimals):
    """Mean accuracy over 3 runs (CapyMOA's LTM compression is unseeded;
    ours uses seeds 1-3). `decimals=1` gives many tied distances and
    duplicated points; with `recalculate_stm_error=True` ours is exact while
    CapyMOA skips the exact check. Measured, CapyMOA -> ours: 0.8006 ->
    0.8102, 0.7963 -> 0.8002, 0.8019 -> 0.8056 (CapyMOA's own runs spread
    by up to 0.012). Tolerance 0.01 below CapyMOA."""
    X, y = drift_xy(1600, decimals=decimals)
    kw = dict(k=3, limit=150, min_stm_size=10, relative_ltm_size=0.4, recalculate_stm_error=recalculate)
    theirs = []
    for _ in range(3):
        stream = capymoa["stream"].NumpyStream(X, y)
        theirs.append((predictions(stream, capymoa["classifier"].SAMkNN(stream.get_schema(), **kw)) == y).mean())
    ours = [(predictions(rst.NumpyStream(X, y), rc.SAMkNN(rst.NumpyStream(X, y).get_schema(), random_seed=s, **kw)) == y).mean()
            for s in (1, 2, 3)]
    print("SAMkNN accuracy: capymoa", np.mean(theirs), "ours", np.mean(ours))
    assert np.mean(ours) >= np.mean(theirs) - 0.01


def test_samknn_close_to_capymoa_as_shipped(capymoa):
    """Without injecting anything MOA's LTM compression is random, so only
    statistical agreement is possible. Measured on this stream (3 runs
    each): accuracy CapyMOA 0.817-0.819, ours 0.821; agreement between a
    CapyMOA run and one of ours 0.940, which is what two CapyMOA runs agree
    with each other (0.942). The test asks for an accuracy difference below
    0.02 and an agreement no more than 0.03 below CapyMOA's own."""
    X, y = drift_xy(3000, decimals=3)
    kw = dict(k=3, limit=300, min_stm_size=20)
    theirs = []
    for _ in range(3):
        stream = capymoa["stream"].NumpyStream(X, y)
        theirs.append(predictions(stream, capymoa["classifier"].SAMkNN(stream.get_schema(), **kw)))
    ours = [predictions(rst.NumpyStream(X, y), rc.SAMkNN(rst.NumpyStream(X, y).get_schema(), random_seed=s, **kw)) for s in (1, 2, 3)]
    acc_theirs = np.mean([(p == y).mean() for p in theirs])
    acc_ours = np.mean([(p == y).mean() for p in ours])
    agreement = np.mean([(a == b).mean() for a in theirs for b in ours])
    among_theirs = np.mean([(theirs[i] == theirs[j]).mean() for i in range(3) for j in range(i)])
    print("SAMkNN as shipped: accuracy", acc_theirs, acc_ours, "agreement", agreement, "CapyMOA with itself", among_theirs)
    assert abs(acc_theirs - acc_ours) < 0.02 and agreement > among_theirs - 0.03


def test_samknn_exact_recalculation_and_nominal_default():
    """`recalculate_stm_error=True` (exact) and the default incremental mode
    are different algorithms with similar accuracy; nominal features are
    compared by equality unless `nominal_as_numeric` is set."""
    X, y = drift_xy(1500)
    schema = rst.NumpyStream(X, y).get_schema()
    kw = dict(k=3, limit=200, min_stm_size=10)
    inc = predictions(rst.NumpyStream(X, y), rc.SAMkNN(schema, **kw))
    exact = predictions(rst.NumpyStream(X, y), rc.SAMkNN(schema, recalculate_stm_error=True, **kw))
    assert abs((inc == y).mean() - (exact == y).mean()) < 0.05
    # A nominal feature whose category numbers are unrelated to the classes.
    rng = np.random.default_rng(0)
    cat = rng.integers(0, 6, 2000)
    yc = (np.isin(cat, [0, 3, 4])).astype(int)
    Xc = np.column_stack([cat.astype(float), rng.random(2000)])
    s = rst.Schema.from_custom(["c", "v", "class"], "class", {"class": ["n", "p"], "c": list("abcdef")})
    acc = {}
    for compat in (False, True):
        m = rs.SAMkNN(2, 2, [6, 0], k=3, limit=400, min_stm_size=20, nominal_as_numeric=compat)
        ok = 0
        for i in range(2000):
            ok += int(m.predict_one(Xc[i]) == yc[i])
            m.learn_one(Xc[i], int(yc[i]))
        acc[compat] = ok / 2000
    assert s.get_num_attributes() == 2
    assert acc[False] > 0.97 and acc[False] >= acc[True]


# ------------------------------------------------------------------ CSMOTE
def write_imbalanced_arff(path, n=12000, seed=5, minority=0.08):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < minority).astype(int)
    X = rng.normal(size=(n, 4)) + y[:, None] * np.array([1.5, 1.0, 0.0, 0.5])
    X[:, 1] *= 50
    with open(path, "w") as f:
        f.write("@relation g\n" + "".join(f"@attribute a{j} numeric\n" for j in range(4)))
        f.write("@attribute class {neg,pos}\n@data\n")
        for row, label in zip(X, y):
            f.write(",".join(f"{v:.5f}" for v in row) + "," + ("pos" if label else "neg") + "\n")
    return y


def test_csmote_parameters_and_counters(tmp_path):
    arff = tmp_path / "imb.arff"
    y = write_imbalanced_arff(arff, n=4000)
    schema = rst.stream_from_file(str(arff)).get_schema()
    with pytest.raises(NotImplementedError):
        rc.CSMOTE(schema, base_learner="trees.HoeffdingTree")
    for bad in ({"neighbors": 0}, {"threshold": 0.7}, {"min_size_allowed": 0}):
        with pytest.raises(ValueError):
            rc.CSMOTE(schema, **bad)
    X3, y3 = make_xy(100, k=3)
    with pytest.raises(ValueError):
        rc.CSMOTE(rst.NumpyStream(X3, y3).get_schema())
    learner = rc.CSMOTE(schema, random_seed=1, base_learner=rc.NaiveBayes(schema), min_size_allowed=20)
    predictions(rst.stream_from_file(str(arff)), learner)
    native = learner.native
    n0, n1 = native.class_counts
    g0, g1 = native.n_generated
    assert native.window_size == n0 + n1 == 4000 and (n0, n1) == (int((y == 0).sum()), int((y == 1).sum()))
    assert n0 + g0 == n1 + g1  # threshold 0.5: both totals are kept equal
    clone = rs.from_bytes(native.to_bytes())
    assert type(clone).__name__ == "CSMOTE" and clone.n_generated == native.n_generated


def test_csmote_is_statistically_equivalent_to_capymoa(capymoa, tmp_path):
    """Randomised (and the base trees differ slightly), so means over 5 seeds
    are compared, with the drift detector disabled on both sides because
    MOA's is inverted. Measured on this stream (12 000 instances, 8 %
    minority), mean ± std over seeds 1-5: accuracy CapyMOA 0.8076 ± 0.0048,
    ours 0.7989 ± 0.0025; minority recall 0.7829 ± 0.0041 vs 0.7867 ± 0.0017;
    minority F1 0.3919 ± 0.0048 vs 0.3826 ± 0.0027 (plain Hoeffding tree:
    0.9336 / 0.36 / 0.4619). Tolerances: 0.02, 0.06 and 0.04."""
    arff = tmp_path / "imb.arff"
    write_imbalanced_arff(arff)

    def scores(stream_mod, make):
        rows = []
        for seed in range(1, 6):
            stream = stream_mod.stream_from_file(str(arff))
            learner = make(stream.get_schema(), seed)
            ys, ps = [], []
            while stream.has_more_instances():
                inst = stream.next_instance()
                p = learner.predict(inst)
                ps.append(0 if p is None else p)
                ys.append(inst.y_index)
                learner.train(inst)
            ys, ps = np.array(ys), np.array(ps)
            tp = ((ps == 1) & (ys == 1)).sum()
            recall, precision = tp / (ys == 1).sum(), tp / max((ps == 1).sum(), 1)
            rows.append(((ps == ys).mean(), recall, 2 * precision * recall / max(precision + recall, 1e-12)))
        return np.array(rows)

    theirs = scores(capymoa["stream"], lambda s, seed: capymoa["classifier"].CSMOTE(s, random_seed=seed, disable_drift_detection=True))
    ours = scores(rst, lambda s, seed: rc.CSMOTE(s, random_seed=seed, disable_drift_detection=True))
    plain = scores(rst, lambda s, seed: rc.HoeffdingTree(s, grace_period=200, confidence=1e-7))[:1]
    print("CSMOTE accuracy/recall/F1 CapyMOA", theirs.mean(0), theirs.std(0), "ours", ours.mean(0), ours.std(0), "plain tree", plain[0])
    diff = np.abs(theirs.mean(0) - ours.mean(0))
    assert diff[0] < TOL_ACC and diff[1] < TOL_REC and diff[2] < TOL_F1, (theirs.mean(0), ours.mean(0))
    # And it does what it is for: far better minority recall than the plain tree.
    assert ours.mean(0)[1] > plain[0][1] + 0.1


TOL_ACC, TOL_REC, TOL_F1 = 0.02, 0.06, 0.04  # measured differences: 0.0087, 0.0038, 0.0093
