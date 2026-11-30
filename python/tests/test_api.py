"""Tests of the Python API, including equivalence with the Rust interface.

Run: pytest python/tests   (needs `maturin develop --release` and, for the
Rust-equivalence tests, `cargo build --release -p fugaxml`).
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import fugaxml as rs

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "target" / "release" / "fugaxml"


def make_stream(n=6000, seed=0, n_features=4, n_classes=3):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_classes, n_features)) * 2.0
    y = rng.integers(0, n_classes, size=n).astype(np.uint32)
    X = centers[y] + rng.normal(size=(n, n_features))
    return np.ascontiguousarray(X), y


MODELS = {
    "nb": lambda nf, k, **kw: rs.NaiveBayes(nf, k),
    "ht": lambda nf, k, **kw: rs.HoeffdingTree(nf, k),
    "ozabag": lambda nf, k, **kw: rs.OzaBag(nf, k, n_models=5, **kw),
    "arf": lambda nf, k, **kw: rs.AdaptiveRandomForest(nf, k, n_models=5, **kw),
}


@pytest.fixture(scope="module")
def arff_files(tmp_path_factory):
    if not CLI.exists():
        pytest.skip("CLI not built: cargo build --release -p fugaxml")
    d = tmp_path_factory.mktemp("data")
    files = {}
    for name, args in {
        "sea": ["sea", "--n", "8000", "--concept-len", "2000", "--noise", "0.05", "--seed", "4"],
        "mixed": ["mixed", "--n", "8000", "--missing", "0.1", "--seed", "5"],
    }.items():
        files[name] = d / f"{name}.arff"
        subprocess.run([str(CLI), "gen", *args, "--out", str(files[name])], check=True, capture_output=True)
    return files


# ---------------------------------------------------------------- Rust <-> Python equivalence
@pytest.mark.parametrize("data", ["sea", "mixed"])
@pytest.mark.parametrize("model", ["nb", "ht", "ozabag", "arf"])
def test_python_and_rust_interfaces_give_identical_results(arff_files, data, model):
    """The CLI drives the Rust API directly; Python must reproduce it exactly."""
    path = arff_files[data]
    extra = {"ozabag": ["--trees", "5"], "arf": ["--trees", "5"]}.get(model, [])
    out = subprocess.run(
        [str(CLI), "run", "--data", str(path), "--model", model, "--window", "1000", "--seed", "3", *extra],
        check=True, capture_output=True, text=True,
    ).stdout
    rust = json.loads(out.strip().splitlines()[-1])

    X, y, info = rs.read_arff(str(path))
    kw = {"seed": 3} if model in ("ozabag", "arf") else {}
    nf, k, cat = info["n_features"], info["n_classes"], info["categorical"]
    m = {
        "nb": lambda: rs.NaiveBayes(nf, k, cat),
        "ht": lambda: rs.HoeffdingTree(nf, k, cat),
        "ozabag": lambda: rs.OzaBag(nf, k, cat, n_models=5, **kw),
        "arf": lambda: rs.AdaptiveRandomForest(nf, k, cat, n_models=5, **kw),
    }[model]()
    py = m.prequential(X, y, window_size=1000)

    assert py["instances"] == rust["instances"]
    assert py["confusion_matrix"].ravel().tolist() == rust["confusion_matrix"]
    assert py["accuracy"] == rust["accuracy"]
    assert py["macro_f1"] == rust["macro_f1"]
    assert py["log_loss"] == rust["log_loss"]  # bit-identical probabilities
    assert [w["accuracy"] for w in py["windows"]] == rust["window_accuracy"]
    assert m.model_bytes == rust["model_bytes"]


def test_read_arff_matches_generator_schema(arff_files):
    X, y, info = rs.read_arff(str(arff_files["mixed"]))
    assert X.dtype == np.float64 and X.flags.c_contiguous and X.shape == (8000, 6)
    assert y.dtype == np.uint32 and y.shape == (8000,)
    assert info["categorical"] == [0, 4, 0, 3, 0, 5]
    assert info["n_classes"] == 3
    assert np.isnan(X).any()
    with pytest.raises(OSError):
        rs.read_arff("/nonexistent/file.arff")


# ---------------------------------------------------------------- protocol
@pytest.mark.parametrize("model", list(MODELS))
def test_block_prequential_equals_single_sample_loop(model):
    X, y = make_stream()
    a, b = MODELS[model](4, 3), MODELS[model](4, 3)
    res = a.prequential(X, y, store_predictions=True)
    preds = np.empty(len(y), dtype=np.uint32)
    probas = np.empty((len(y), 3))
    for i in range(len(y)):
        preds[i] = b.predict_one(X[i])
        probas[i] = b.predict_proba_one(X[i])
        b.learn_one(X[i], int(y[i]))
    assert np.array_equal(res["predictions"], preds)
    assert res["accuracy"] == pytest.approx((preds == y).mean(), abs=0)
    ll = -np.log(np.clip(probas[np.arange(len(y)), y], 1e-15, 1 - 1e-15)).mean()
    assert res["log_loss"] == pytest.approx(ll, rel=1e-12)
    # After the same stream both models answer identically on arrays, too.
    assert np.array_equal(a.predict(X[:500]), b.predict(X[:500]))
    assert np.array_equal(a.predict_proba(X[:500]), b.predict_proba(X[:500]))
    assert np.array_equal(a.predict(X[:500]), a.predict_proba(X[:500]).argmax(axis=1))


@pytest.mark.parametrize("model", list(MODELS))
def test_untrained_model_is_uniform_and_predicts_class_zero(model):
    m = MODELS[model](4, 3)
    x = np.zeros(4)
    assert m.predict_one(x) == 0
    np.testing.assert_array_equal(m.predict_proba_one(x), np.full(3, 1 / 3))
    X, y = make_stream(10)
    res = m.prequential(X[:1], y[:1], store_predictions=True)
    assert res["predictions"].tolist() == [0]
    assert res["log_loss"] == pytest.approx(np.log(3))


def test_no_label_leakage_on_noise():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20000, 5))
    y = rng.integers(0, 2, size=20000).astype(np.uint32)
    for model in MODELS:
        acc = MODELS[model](5, 2).prequential(X, y)["accuracy"]
        assert acc < 0.52, f"{model}: {acc} on pure noise"  # > 5 sd above 0.5


def test_evaluator_accumulates_across_blocks():
    X, y = make_stream(5000)
    whole = rs.HoeffdingTree(4, 3).prequential(X, y, window_size=500, store_predictions=True)
    m = rs.HoeffdingTree(4, 3)
    ev = rs.PrequentialEvaluator(3, window_size=500, store_predictions=True)
    for lo, hi in [(0, 1), (1, 700), (700, 701), (701, 4096), (4096, 5000)]:
        ev.process(m, X[lo:hi], y[lo:hi])
    assert ev.instances == 5000
    assert ev.accuracy == whole["accuracy"] and ev.macro_f1 == whole["macro_f1"] and ev.log_loss == whole["log_loss"]
    assert np.array_equal(ev.predictions, whole["predictions"])
    assert np.array_equal(ev.confusion_matrix, whole["confusion_matrix"])
    assert ev.confusion_matrix.sum() == 5000
    assert [w["end"] for w in ev.windows] == list(range(500, 5001, 500))
    assert ev.seconds > 0 and ev.instances_per_second > 0
    assert ev.summary()["accuracy"] == ev.accuracy


def test_metrics_match_numpy_reference():
    X, y = make_stream(4000)
    res = rs.NaiveBayes(4, 3).prequential(X, y, store_predictions=True)
    p = res["predictions"]
    cm = np.zeros((3, 3), dtype=np.uint64)
    np.add.at(cm, (y, p), 1)
    assert np.array_equal(res["confusion_matrix"], cm)
    f1 = [2 * cm[c, c] / (cm[c].sum() + cm[:, c].sum()) for c in range(3)]
    assert res["macro_f1"] == pytest.approx(np.mean(f1), rel=1e-12)
    assert res["accuracy"] == pytest.approx((p == y).mean(), abs=0)


# ---------------------------------------------------------------- reproducibility and threads
@pytest.mark.parametrize("model", ["ozabag", "arf"])
def test_seeds_and_thread_counts(model):
    X, y = make_stream(8000, seed=3)
    run = lambda **kw: MODELS[model](4, 3, **kw).prequential(X, y, store_predictions=True)  # noqa: E731
    a, b, c = run(seed=7), run(seed=7), run(seed=8)
    assert np.array_equal(a["predictions"], b["predictions"]) and a["log_loss"] == b["log_loss"]
    assert a["log_loss"] != c["log_loss"]
    par = run(seed=7, n_jobs=3)
    assert np.array_equal(a["predictions"], par["predictions"]) and a["log_loss"] == par["log_loss"]


def test_arf_reacts_to_drift_and_reports_it():
    rng = np.random.default_rng(5)
    X = rng.uniform(0, 10, size=(12000, 3))
    y = (X[:, 0] + X[:, 1] <= 8).astype(np.uint32)
    y[6000:] ^= 1  # abrupt label reversal
    m = rs.AdaptiveRandomForest(3, 2, n_models=10, seed=1)
    res = m.prequential(X, y, window_size=2000)
    assert m.n_drifts > 0 and m.n_warnings > 0
    acc = [w["accuracy"] for w in res["windows"]]
    assert acc[2] > 0.9 and acc[5] > 0.9, acc  # before the drift, and recovered after it
    static = rs.AdaptiveRandomForest(3, 2, n_models=10, seed=1, drift_detection=False)
    acc_static = [w["accuracy"] for w in static.prequential(X, y, window_size=2000)["windows"]]
    assert static.n_drifts == 0
    # In the 2000 instances right after the drift (measured: 0.953 vs 0.860;
    # later the static forest catches up because its leaves keep learning).
    assert acc[3] > acc_static[3] + 0.05, (acc, acc_static)
    assert m.n_models == 10 and m.subspace_size == 2 and m.n_jobs == 1


# ---------------------------------------------------------------- features of the models
def test_weights_categoricals_and_missing_values():
    rng = np.random.default_rng(2)
    n = 4000
    cat = rng.integers(0, 3, size=n)
    num = rng.normal(size=n)
    y = ((cat == 1) | (num > 1.0)).astype(np.uint32)
    X = np.column_stack([cat.astype(float), num])
    X[rng.random(n) < 0.1, 1] = np.nan
    for cls in (rs.NaiveBayes, rs.HoeffdingTree):
        m = cls(2, 2, categorical=[3, 0])
        assert m.prequential(X, y)["accuracy"] > 0.85
        p = m.predict_proba(np.array([[1.0, np.nan], [0.0, -1.0]]))
        assert p[0, 1] > 0.9 and p[1, 0] > 0.8
    # sample_weight=2 behaves like duplicating every row
    a, b = rs.NaiveBayes(2, 2, categorical=[3, 0]), rs.NaiveBayes(2, 2, categorical=[3, 0])
    a.learn(X, y, sample_weight=np.full(n, 2.0))
    b.learn(np.repeat(X, 2, axis=0), np.repeat(y, 2))
    np.testing.assert_allclose(a.predict_proba(X[:200]), b.predict_proba(X[:200]), rtol=1e-9)


def test_tree_parameters_and_introspection():
    X, y = make_stream(20000, seed=4)
    small = rs.HoeffdingTree(4, 3, max_depth=1, grace_period=50, split_confidence=0.01)
    big = rs.HoeffdingTree(4, 3, grace_period=50, split_confidence=0.01)
    small.learn(X, y)
    big.learn(X, y)
    assert small.depth == 1 and small.n_nodes == 3
    assert big.depth > 1 and big.n_leaves > 2 and big.model_bytes > small.model_bytes
    big.reset()
    assert big.n_nodes == 1 and big.predict_one(X[0]) == 0
    for lp in ("mc", "nb", "nba"):
        for crit in ("info_gain", "gini"):
            acc = rs.HoeffdingTree(4, 3, leaf_prediction=lp, split_criterion=crit).prequential(X[:5000], y[:5000])["accuracy"]
            assert acc > 0.7, (lp, crit, acc)
    assert rs.OzaBag(4, 3, base="naive_bayes", n_models=3).prequential(X[:3000], y[:3000])["accuracy"] > 0.7


def test_adwin():
    rng = np.random.default_rng(0)
    a = rs.Adwin(delta=0.002)
    stream = np.concatenate([rng.random(5000) < 0.2, rng.random(3000) < 0.7]).astype(np.float64)
    hits = a.update_many(stream)
    assert hits.dtype == np.int64 and len(hits) >= 1
    assert 5000 <= hits[hits >= 5000][0] < 5400  # detected soon after the change
    assert abs(a.mean - 0.7) < 0.06 and a.width < 3600 and a.n_detections == len(hits)
    assert 0.0 <= a.variance <= 0.25 and a.total == pytest.approx(a.mean * a.width)
    b = rs.Adwin(delta=0.002)
    assert [i for i, v in enumerate(stream) if b.update(float(v))] == hits.tolist()
    b.reset()
    assert b.width == 0 and not b.drift_detected
    with pytest.raises(ValueError):
        rs.Adwin(delta=0.0)


# ---------------------------------------------------------------- input validation
def test_array_validation_messages():
    X, y = make_stream(100)
    m = rs.NaiveBayes(4, 3)
    with pytest.raises(TypeError, match="float64"):
        m.prequential(X.astype(np.float32), y)
    with pytest.raises(TypeError, match="float64"):
        m.prequential(X.tolist(), y)
    with pytest.raises(TypeError, match="2-D"):
        m.prequential(X[0], y)
    with pytest.raises(ValueError, match="C-contiguous"):
        m.prequential(np.asfortranarray(X), y)
    with pytest.raises(ValueError, match="C-contiguous"):
        m.prequential(X[::2], y[::2])
    with pytest.raises(ValueError, match="columns"):
        m.prequential(np.ascontiguousarray(X[:, :3]), y)
    with pytest.raises(ValueError, match="rows"):
        m.prequential(X, y[:50])
    with pytest.raises(TypeError, match="integer"):
        m.prequential(X, y.astype(np.float64))
    with pytest.raises(ValueError, match="label"):
        m.prequential(X, np.full(100, 3, dtype=np.uint32))
    with pytest.raises(ValueError, match="label"):
        m.prequential(X, np.full(100, -1, dtype=np.int64))
    with pytest.raises(ValueError, match="weight"):
        m.learn(X, y, sample_weight=np.full(100, -1.0))
    with pytest.raises(ValueError, match="values"):
        m.predict_one(np.zeros(3))
    with pytest.raises(ValueError, match="weight"):
        m.learn_one(X[0], 0, weight=float("nan"))
    with pytest.raises(ValueError, match="label"):
        m.learn_one(X[0], 3)
    # Nothing above may have trained the model.
    np.testing.assert_array_equal(m.predict_proba_one(X[0]), np.full(3, 1 / 3))
    # Accepted variants: int64 / int32 labels, non-contiguous y, a contiguous row view.
    m.prequential(X, y.astype(np.int64))
    m.prequential(X, y.astype(np.int32))
    m.learn(np.ascontiguousarray(X[::2]), y[::2])
    m.learn_one(X[3], 1)

    c = rs.NaiveBayes(2, 2, categorical=[3, 0])
    with pytest.raises(ValueError, match="categorical"):
        c.learn(np.array([[3.0, 0.0]]), np.array([0], dtype=np.uint32))
    with pytest.raises(ValueError, match="categorical"):
        c.predict(np.array([[0.5, 0.0]]))


def test_constructor_validation():
    with pytest.raises(ValueError):
        rs.NaiveBayes(0, 2)
    with pytest.raises(ValueError):
        rs.NaiveBayes(3, 1)
    with pytest.raises(ValueError):
        rs.NaiveBayes(3, 2, categorical=[0, 2])
    with pytest.raises(ValueError):
        rs.HoeffdingTree(3, 2, leaf_prediction="x")
    with pytest.raises(ValueError):
        rs.HoeffdingTree(3, 2, split_confidence=0.0)
    with pytest.raises(ValueError):
        rs.OzaBag(3, 2, n_models=0)
    with pytest.raises(ValueError):
        rs.OzaBag(3, 2, base="svm")
    with pytest.raises(ValueError):
        rs.AdaptiveRandomForest(3, 2, max_features=1.5)
    with pytest.raises(ValueError):
        rs.AdaptiveRandomForest(3, 2, max_features="half")
    assert rs.AdaptiveRandomForest(10, 2, n_models=1, max_features="sqrt").subspace_size == 4
    assert rs.AdaptiveRandomForest(10, 2, n_models=1, max_features=3).subspace_size == 3
    assert rs.AdaptiveRandomForest(10, 2, n_models=1).subspace_size == 6
    assert isinstance(rs.NaiveBayes(3, 2), rs.Classifier)


# ---------------------------------------------------------------- persistence (array API)
@pytest.mark.parametrize("model", list(MODELS))
def test_native_save_load_bytes_pickle_and_deepcopy(model, tmp_path):
    import copy
    import pickle

    X, y = make_stream(5000, seed=9)
    m = MODELS[model](4, 3)
    m.prequential(X[:3000], y[:3000])
    path = tmp_path / "m.fxm"
    m.save(path)
    copies = [rs.load(path), rs.load(str(path)), rs.from_bytes(m.to_bytes()), pickle.loads(pickle.dumps(m)), copy.deepcopy(m)]
    expected = m.prequential(X[3000:], y[3000:], store_predictions=True)
    for c in copies:
        assert type(c) is type(m) and (c.n_features, c.n_classes) == (4, 3)
        got = c.prequential(X[3000:], y[3000:], store_predictions=True)
        assert np.array_equal(got["predictions"], expected["predictions"]) and got["log_loss"] == expected["log_loss"]
    assert path.read_bytes()[:8] == b"FUGAXML\0"


def test_loading_bad_model_files_fails_cleanly(tmp_path):
    m = rs.HoeffdingTree(4, 3)
    data = m.to_bytes()
    with pytest.raises(RuntimeError, match="not a fugaxml model"):
        rs.from_bytes(b"definitely not a model")
    with pytest.raises(RuntimeError, match="checksum"):
        rs.from_bytes(data[:-3])
    with pytest.raises(RuntimeError, match="checksum"):
        rs.from_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(RuntimeError, match="version"):
        rs.from_bytes(data[:8] + b"\xff\xff" + data[10:])
    with pytest.raises(OSError):
        rs.load(tmp_path / "missing.fxm")
    a = rs.Adwin(0.01)
    for v in [0.0] * 200 + [1.0] * 200:
        a.update(v)
    with pytest.raises(RuntimeError, match="cannot be loaded"):
        rs.from_bytes(a.to_bytes())  # an ADWIN is not a classifier
    import pickle

    b = pickle.loads(pickle.dumps(a))
    assert (b.width, b.mean, b.n_detections, b.delta) == (a.width, a.mean, a.n_detections, 0.01)
    assert rs.Adwin.from_bytes(a.to_bytes()).width == a.width


# ---------------------------------------------------------------- metrics objects
def test_metrics_and_sliding_metrics_objects():
    m = rs.Metrics(3)
    pairs = [(0, 0), (1, 0), (2, 2), (1, 1), (0, 0), (2, 1)]
    for t, p in pairs:
        m.update(t, p)
    assert m.instances == 6 and m.n_classes == 3
    assert m.accuracy() == pytest.approx(4 / 6) and m.kappa() == pytest.approx(0.5)
    assert m.kappa_t() == pytest.approx(0.6) and m.kappa_m() == pytest.approx(1 / 3)
    assert [m.precision(c) for c in range(3)] == pytest.approx([2 / 3, 0.5, 1.0])
    assert [m.recall(c) for c in range(3)] == pytest.approx([1.0, 0.5, 0.5])
    assert m.f1(0) == pytest.approx(0.8) and m.macro_precision() == pytest.approx(13 / 18)
    assert m.macro_recall() == pytest.approx(2 / 3) and m.macro_f1_all_classes() == pytest.approx(0.655556, abs=1e-6)
    assert m.macro_f1() == m.macro_f1_all_classes()  # every class occurs here
    assert m.confusion_matrix.tolist() == [[2, 0, 0], [1, 1, 0], [0, 1, 1]] and np.isnan(m.roc_auc_hard())
    assert m.log_loss() == pytest.approx(0.0, abs=1e-12)
    m.update(0, 1, proba=0.25)
    assert m.log_loss() == pytest.approx(-np.log(0.25) / 7)
    for bad in ((3, 0), (0, 3)):
        with pytest.raises(ValueError):
            m.update(*bad)
    with pytest.raises(ValueError):
        m.precision(5)
    with pytest.raises(ValueError):
        rs.Metrics(1)

    s = rs.SlidingMetrics(3, 4)
    for t, p in pairs:
        s.update(t, p)
    snap = s.snapshot()
    assert s.instances == 6 and snap.instances == 4 and snap.accuracy() == 0.75
    assert snap.confusion_matrix.tolist() == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]
    with pytest.raises(ValueError):
        rs.SlidingMetrics(3, 0)
    with pytest.raises(ValueError):
        s.update(0, 9)


def test_evaluator_snapshots_match_manual_metrics():
    X, y = make_stream(2500, seed=12)
    ev = rs.PrequentialEvaluator(3, store_predictions=True, snapshot_every=1000)
    ev.process(rs.NaiveBayes(4, 3), X, y)
    preds = ev.predictions
    cum, win = ev.cumulative_snapshots, ev.sliding_snapshots
    assert len(cum) == len(win) == 2 and ev.cumulative_metrics.instances == 2500
    for i, (c, w) in enumerate(zip(cum, win)):
        end = (i + 1) * 1000
        assert c.instances == end and w.instances == 1000
        assert c.accuracy() == pytest.approx((preds[:end] == y[:end]).mean())
        assert w.accuracy() == pytest.approx((preds[end - 1000:end] == y[end - 1000:end]).mean())
    now = ev.sliding_now
    assert now.instances == 1000 and now.accuracy() == pytest.approx((preds[1500:] == y[1500:]).mean())
    manual = rs.Metrics(3)
    for t, p in zip(y.tolist(), preds.tolist()):
        manual.update(t, p)
    for name in ("accuracy", "kappa", "kappa_t", "kappa_m", "macro_precision", "macro_recall"):
        assert getattr(ev.cumulative_metrics, name)() == getattr(manual, name)()
    plain = rs.PrequentialEvaluator(3)
    assert plain.sliding_now is None and plain.cumulative_snapshots == []


def test_vote_one_distinguishes_no_information():
    X, y = make_stream(50)
    for name, make in MODELS.items():
        m = make(4, 3)
        assert m.vote_one(X[0]) is None, name
        m.learn_one(X[0], int(y[0]))
        v = m.vote_one(X[0])
        assert v.shape == (3,) and v.sum() == pytest.approx(1.0) and int(v.argmax()) == m.predict_one(X[0])
    moa_like = rs.HoeffdingTree(1, 2, leaf_prediction="nb", nb_zero_fallback=False)
    default = rs.HoeffdingTree(1, 2, leaf_prediction="nb")
    for t in (moa_like, default):
        for v, c in [(1.0, 0), (1.0, 0), (1.0, 0), (5.0, 1)]:
            t.learn_one(np.array([v]), c)
    assert moa_like.vote_one(np.array([3.0])) is None and moa_like.predict_one(np.array([3.0])) == 0
    np.testing.assert_array_equal(default.vote_one(np.array([3.0])), [0.75, 0.25])


# ---------------------------------------------------------------- CSV
def test_read_csv_with_nominal_columns_and_options(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id;colour;size;label;code\n1;red;1.5;yes;7\n2;blue;?;no;8\n3;;2.5;yes;7\n4;red;NA;no;9\n")
    X, y, info = rs.read_csv(str(p), class_index=3, nominal=[4], delimiter=";")
    assert info["feature_names"] == ["id", "colour", "size", "code"] and info["categorical"] == [0, 2, 0, 3]
    assert info["class_names"] == ["no", "yes"] and info["categories"][1] == ["blue", "red"]
    assert y.tolist() == [1, 0, 1, 0] and X[0].tolist() == [1.0, 1.0, 1.5, 0.0]
    assert np.isnan(X[1, 2]) and np.isnan(X[2, 1]) and np.isnan(X[3, 2])
    X2, y2, _ = rs.read_csv(str(p), class_index=-2, nominal=[4], delimiter=";")
    assert np.array_equal(y, y2)
    m = rs.HoeffdingTree(info["n_features"], info["n_classes"], info["categorical"])
    m.learn(X, y)  # the arrays are valid model input as they are
    with pytest.raises(ValueError, match="class_index"):
        rs.read_csv(str(p), class_index=9, delimiter=";")
    with pytest.raises(ValueError):
        rs.read_csv(str(p))  # wrong delimiter: a single column
    bad = tmp_path / "bad.csv"
    bad.write_text("a,label\n1,x\n2,\n")
    with pytest.raises(ValueError, match="line 3"):
        rs.read_csv(str(bad))


def test_missing_split_modes():
    """A missing value on a split feature: 'weighted' mixes the branches,
    'most_common' follows the heaviest one, 'stop' is MOA (split node counts,
    no training)."""
    rng = np.random.default_rng(4)
    X = rng.random((3000, 2))
    y = (X[:, 1] > 0.7).astype(np.int64)
    kw = dict(leaf_prediction="mc", max_depth=1)
    trees = {m: rs.HoeffdingTree(2, 2, missing_split=m, **kw) for m in ("weighted", "most_common", "stop")}
    for t in trees.values():
        t.learn(X, y)
        assert t.n_nodes == 3
    lo, hi, nan = np.array([[0.5, 0.1]]), np.array([[0.5, 0.95]]), np.array([[0.5, np.nan]])
    w = trees["weighted"].predict_proba(nan)[0]
    assert w.sum() == pytest.approx(1.0) and 0.6 < w[0] < 0.8
    np.testing.assert_array_equal(trees["most_common"].predict_proba(nan), trees["most_common"].predict_proba(lo))
    assert trees["stop"].predict_proba(nan)[0, 0] == pytest.approx((y == 0).mean(), abs=0.05)
    hi_before = trees["weighted"].predict_proba(hi)
    for t in trees.values():
        t.learn(np.repeat(nan, 2000, axis=0), np.ones(2000, dtype=np.int64))
    assert trees["weighted"].predict_proba(lo)[0, 1] > 0.3 and trees["most_common"].predict_proba(lo)[0, 1] > 0.3
    np.testing.assert_array_equal(trees["weighted"].predict_proba(hi), hi_before)
    assert trees["stop"].predict_proba(lo)[0, 0] > 0.95
    with pytest.raises(ValueError, match="missing_split"):
        rs.HoeffdingTree(2, 2, missing_split="nope")
    # The option reaches the ensembles and survives a save/load round trip.
    for make in (rs.OzaBag, rs.AdaptiveRandomForest):
        m = make(2, 2, n_models=3, missing_split="stop")
        m.learn(X, y)
        np.testing.assert_array_equal(rs.from_bytes(m.to_bytes()).predict_proba(nan), m.predict_proba(nan))


def test_missing_split_default_beats_moa_mode_on_missing_data(arff_files):
    """Measured on this stream (8000 rows, 10 % missing): see the assertion message."""
    X, y, info = rs.read_arff(str(arff_files["mixed"]))
    acc = {}
    for mode in ("weighted", "stop"):
        m = rs.HoeffdingTree(info["n_features"], info["n_classes"], info["categorical"], missing_split=mode)
        acc[mode] = m.prequential(X, y)["accuracy"]
    assert acc["weighted"] > acc["stop"] + 0.005, acc
