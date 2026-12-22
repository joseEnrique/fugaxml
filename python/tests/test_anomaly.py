"""Anomaly detectors of `fugaxml.anomaly` other than HalfSpaceTrees:
API, reproducibility, label independence and comparison with CapyMOA.

The detectors are randomised and cannot share random numbers with CapyMOA,
so the comparison is statistical: AUC and score scale (median inlier and
outlier score) averaged over seeds. The full comparison (5 seeds, 4 streams
of 4000 instances, default parameters) is `benchmarks/anomaly_compare.py`;
here the streams and ensembles are small so that CapyMOA's pure-Python
detectors finish in seconds.
"""
import importlib
import pickle

import numpy as np
import pytest

import fugaxml as rs
import fugaxml.anomaly as ra
from fugaxml.core import Instance
from fugaxml.evaluation import prequential_evaluation_anomaly
from fugaxml.stream import NumpyStream


@pytest.fixture(scope="module")
def capymoa():
    """The real CapyMOA modules, or skip."""
    try:
        return {name: importlib.import_module(f"capymoa.{name}") for name in ("stream", "anomaly", "evaluation")}
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


def _anomaly_data(seed, n=6000, nf=4, kind="three"):
    """Same streams as `_anomaly_data` in test_compat.py."""
    r = np.random.default_rng(seed)
    labels = (r.random(n) < 0.05).astype(np.int64)
    if kind == "three":
        centres = np.array([[0.2] * nf, [0.5] * nf, [0.8] * nf])
        X = np.clip(centres[r.integers(0, 3, size=n)] + r.normal(size=(n, nf)) * 0.04, 0, 1)
    else:
        X = np.clip(0.3 + r.normal(size=(n, nf)) * 0.12, 0, 1)
    X[labels == 1] = r.random((int(labels.sum()), nf))
    return X, labels


# name -> (small configuration, seed argument, score before the model exists, instances of warm-up)
SMALL = {
    "OnlineIsolationForest": (dict(num_trees=8, window_size=256), "random_seed", 1.0, 33),
    "StreamingIsolationForest": (dict(window_size=128, n_trees=10), "seed", 0.5, 128),
    "RSHash": (dict(m=20, s=300, p=2000), "seed", 0.0, 300),
    "Loda": (dict(n_projections=20, window_size=128), "random_state", 0.0, 128),
    "RobustRandomCutForest": (dict(tree_size=64, n_trees=10), "random_state", 0.5, 1),
    "StreamRHF": (dict(num_trees=5), "random_seed", 1.0, 1),
    "IForestASD": (dict(window_size=256, n_trees=30, sample_size=128), "random_state", 0.5, 256),
    "AdaptiveIsolationForest": (dict(window_size=128, n_trees=30), "seed", 0.5, 128),
}


def _make(name, schema, seed, **extra):
    kwargs, seed_arg, _, _ = SMALL[name]
    return getattr(ra, name)(schema, **kwargs, **{seed_arg: seed}, **extra)


@pytest.mark.parametrize("name", list(SMALL))
def test_detector_api_and_reproducibility(name):
    X, labels = _anomaly_data(1, n=1500, kind="wide")
    stream = NumpyStream(X, labels)
    schema = stream.get_schema()
    _, _, initial, warm_up = SMALL[name]
    fast = prequential_evaluation_anomaly(stream, _make(name, schema, 1), window_size=500, store_predictions=True)
    slow = prequential_evaluation_anomaly(stream, _make(name, schema, 1), window_size=500, store_predictions=True, optimise=False)
    np.testing.assert_array_equal(fast.predictions(), slow.predictions())
    scores = fast.predictions()
    assert np.isfinite(scores).all() and len(fast.windowed.auc()) == 3
    assert (scores[:warm_up] == initial).all() and not (scores[warm_up:] == initial).all()
    # Measured: 0.78 (StreamRHF, RSHash) to 0.93 (RobustRandomCutForest) with these small ensembles.
    assert fast.cumulative.auc() == slow.cumulative.auc() > 0.7
    # Another seed gives other scores; the same seed, the same.
    other = _make(name, schema, 2).native.score_then_learn(X)
    assert not np.array_equal(other, scores)
    np.testing.assert_array_equal(_make(name, schema, 1).native.score_then_learn(X), scores)
    # The detector never sees the label: other labels, same scores.
    shuffled = NumpyStream(X, np.roll(labels, 7))
    again = prequential_evaluation_anomaly(shuffled, _make(name, shuffled.get_schema(), 1), store_predictions=True)
    np.testing.assert_array_equal(again.predictions(), scores)
    # Scoring does not change the model; pickling keeps it; reset forgets it.
    m = _make(name, schema, 1)
    head = m.native.score_then_learn(X[:900])
    np.testing.assert_array_equal(head, scores[:900])
    a, b = m.native.score(X[900:1000]), m.native.score(X[900:1000])
    np.testing.assert_array_equal(a, b)
    assert a[0] == m.score_instance(Instance.from_array(schema, X[900])) == m.native.score_one(X[900])
    clone = pickle.loads(pickle.dumps(m.native))
    assert clone.kind == m.native.kind and clone.model_bytes > 0
    np.testing.assert_array_equal(m.native.score_then_learn(X[900:]), clone.score_then_learn(X[900:]))
    m.native.reset()
    np.testing.assert_array_equal(m.native.score_then_learn(X), scores)
    m.native.reset()
    m.native.learn(X[:900])
    np.testing.assert_array_equal(m.native.score(X[900:1000]), a)
    with pytest.raises(ValueError):
        m.native.score_one(X[0, :2])
    bad = X[:3].copy()
    bad[1, 2] = np.nan
    for call in (m.native.score_then_learn, m.native.score, m.native.learn):
        with pytest.raises(ValueError, match="not finite"):
            call(bad)
    with pytest.raises(ValueError, match="not finite"):
        m.native.learn_one(bad[1])
    with pytest.raises(ValueError):
        ra.AnomalyDetector(None)


def test_detector_options():
    X, labels = _anomaly_data(1, n=50)
    schema = NumpyStream(X, labels).get_schema()
    inst = Instance.from_array(schema, X[0])
    with pytest.raises(NotImplementedError):
        ra.OnlineIsolationForest(schema, n_jobs=4)
    with pytest.raises(ValueError):
        ra.OnlineIsolationForest(schema, split="oblique")
    with pytest.raises(ValueError):
        ra.OnlineIsolationForest(schema, growth_criterion="other")
    with pytest.raises(ValueError):
        ra.Loda(schema, max_bins="sturges")
    with pytest.raises(ValueError):
        ra.IForestASD(schema, window_size=100, sample_size=256)
    with pytest.raises(ValueError):
        ra.RSHash(schema, s=3)
    with pytest.raises(ValueError):
        rs.AnomalyDetector("no_such_detector", 4)
    with pytest.raises(TypeError):
        rs.AnomalyDetector("loda", 4, n_trees=3)
    # predict: as in CapyMOA, except StreamRHF (CapyMOA's is inverted).
    for name in ("StreamingIsolationForest", "RSHash", "Loda", "IForestASD", "AdaptiveIsolationForest"):
        with pytest.raises(NotImplementedError):
            getattr(ra, name)(schema).predict(inst)
    assert ra.OnlineIsolationForest(schema).predict(inst) is None and ra.RobustRandomCutForest(schema).predict(inst) is None
    rhf = ra.StreamRHF(schema, num_trees=5)
    assert rhf.score_instance(inst) == 1.0 and rhf.predict(inst) == 1
    assert str(ra.OnlineIsolationForest(schema)) == "Online Isolation Forest" and str(rhf) == "StreamRHF Anomaly Detector"
    assert str(ra.Loda(schema)) == "Loda"
    # Defaults are CapyMOA's.
    hashes = ra.RSHash(schema)
    assert (hashes.m, hashes.s, hashes.w, hashes.p) == (300, 1000, 4, 10_000)
    assert hashes.native.model_bytes < 1000  # the 48 MB of counters are allocated when the first window is full
    oif = ra.OnlineIsolationForest(schema, window_size=None)
    assert oif.window_size is None and oif.native.kind == "online_isolation_forest"
    assert ra.Loda(schema, max_bins=5).max_bins == 5


def _capymoa_scores(capymoa, name, X, labels, seed):
    kwargs, seed_arg, _, _ = SMALL[name]
    stream = capymoa["stream"].NumpyStream(X, labels, target_type="categorical")
    learner = getattr(capymoa["anomaly"], name)(stream.get_schema(), **kwargs, **{seed_arg: seed})
    res = capymoa["evaluation"].prequential_evaluation_anomaly(stream, learner, store_predictions=True)
    scores = np.array(res.predictions(), dtype=float)
    assert rs.auc(scores, labels.astype(np.uint32)) == pytest.approx(res.cumulative.auc(), abs=1e-12)
    return scores


# name -> (instances, streams, extra arguments of ours, tolerance on the mean AUC, tolerance on the medians).
# Tolerances are about twice the largest difference measured (in the comments: AUC difference
# ours - CapyMOA, and the difference of the inlier / outlier medians relative to the distance
# between CapyMOA's two medians), with a floor of 0.02 on the AUC. They are loose where the
# ensembles are tiny (8 trees for OnlineIsolationForest, 5 for StreamRHF).
AGAINST = {
    "OnlineIsolationForest": (700, ("wide",), {}, 0.13, 0.2),  # +0.065; 0.005 / 0.089
    "StreamingIsolationForest": (800, ("three", "wide"), {}, 0.02, 0.15),  # -0.003, +0.002; up to 0.072
    # CapyMOA's RSHash uses Python's salted hash(): its scores change from one process to the next.
    "RSHash": (1200, ("three", "wide"), {}, 0.02, 0.12),  # -0.000, +0.010; up to 0.054
    "Loda": (1000, ("three", "wide"), {}, 0.02, 0.15),  # -0.006, -0.006; up to 0.066
    "RobustRandomCutForest": (600, ("three", "wide"), {}, 0.045, 0.12),  # -0.003, +0.022; up to 0.055
    # 3 seeds x 5 trees: noisy. Measured AUC 0.8232 against CapyMOA's 0.8782 (-0.055); over 10 seeds
    # 0.8058 against 0.8472 (-0.041, per-seed sd of the difference 0.10). With 25 trees and 600
    # instances (5 seeds) ours is better: 0.8962 against 0.8894. Inlier medians 0.754 / 0.627 (relative 0.416).
    "StreamRHF": (250, ("wide",), {}, 0.08, 0.65),  # -0.055; 0.416 / 0.019
    "IForestASD": (1500, ("three", "wide"), {}, 0.02, 0.12),  # +0.002, +0.004; up to 0.060
    "AdaptiveIsolationForest": (1500, ("three", "wide"), {}, 0.02, 0.13),  # +0.003, -0.003; up to 0.062
}


@pytest.mark.parametrize("name", list(AGAINST))
def test_detector_against_capymoa(capymoa, name):
    """Mean AUC and score scale (median score of inliers and of outliers)
    over 3 seeds against CapyMOA with the same small configuration, on the
    same streams. Measured differences are in the comments of `AGAINST`."""
    n, kinds, extra, tol_auc, tol_median = AGAINST[name]
    warm_up = SMALL[name][3]
    for kind in kinds:
        rows = []
        for seed in (1, 2, 3):
            X, labels = _anomaly_data(seed, n=n, kind=kind)
            theirs = _capymoa_scores(capymoa, name, X, labels, seed)
            stream = NumpyStream(X, labels)
            ours = _make(name, stream.get_schema(), seed, **extra).native.score_then_learn(X)
            # Same warm-up: the same constant score for the same instances.
            np.testing.assert_array_equal(theirs[:warm_up], ours[:warm_up])
            skip = max(warm_up, 300 if n > 600 else 100)
            l, a, b = labels[skip:].astype(np.uint32), theirs[skip:], ours[skip:]
            rows.append((rs.auc(a, l), rs.auc(b, l), np.median(a[l == 0]), np.median(b[l == 0]), np.median(a[l == 1]), np.median(b[l == 1])))
        m = np.mean(rows, axis=0)
        scale = max(abs(m[4] - m[2]), 1e-9)  # distance between CapyMOA's outlier and inlier medians
        print(
            f"{name} {kind}: auc capymoa {m[0]:.4f} ours {m[1]:.4f} ({m[1] - m[0]:+.4f}) | median inlier {m[2]:.4f} / {m[3]:.4f}"
            f" | median outlier {m[4]:.4f} / {m[5]:.4f} | relative {abs(m[2] - m[3]) / scale:.3f} {abs(m[4] - m[5]) / scale:.3f}"
        )
        assert abs(m[0] - m[1]) < tol_auc, (name, kind, m)
        assert abs(m[2] - m[3]) / scale < tol_median and abs(m[4] - m[5]) / scale < tol_median, (name, kind, m)


def test_every_route_gives_the_same_scores_and_a_loaded_model_continues():
    """One call per row, score then train, one block, and a model pickled half way: bit for bit the same."""
    import pickle

    from fugaxml import anomaly
    from fugaxml.core import Instance
    from fugaxml.stream import Schema

    rng = np.random.default_rng(4)
    X = rng.random((1500, 5)) ** 2
    X[:, -1] = np.round(X[:, -1], 1)  # ties
    X[rng.random(1500) < 0.05] = rng.random(5)
    schema = Schema([f"f{i}" for i in range(5)], ["0", "1"])
    makers = [lambda: anomaly.HalfSpaceTrees(schema, random_seed=3), lambda: anomaly.Loda(schema, random_state=3),
              lambda: anomaly.Loda(schema, max_bins=10, random_state=3), lambda: anomaly.RSHash(schema, m=50, s=300, seed=3),
              lambda: anomaly.RobustRandomCutForest(schema, tree_size=64, n_trees=20, random_state=3),
              lambda: anomaly.IForestASD(schema, window_size=256, random_state=3),
              # With threads: the block route uses them, and a loaded model asks for them again.
              lambda: anomaly.RobustRandomCutForest(schema, tree_size=64, n_trees=20, random_state=3, number_of_jobs=3),
              lambda: anomaly.StreamingIsolationForest(schema, n_trees=20, seed=3, number_of_jobs=3),
              lambda: anomaly.StreamRHF(schema, num_trees=20, random_seed=3, number_of_jobs=3),
              lambda: anomaly.StreamRHF(schema, num_trees=20, window_size=7, random_seed=3)]
    for make in makers:
        block = make().native.score_then_learn(X)
        separate, together, resumed = make(), make(), make()
        one, two, three = [], [], []
        for i, x in enumerate(X):
            instance = Instance.from_array(schema, x)
            one.append(separate.score_instance(instance))
            separate.train(instance)
            two.append(together.score_then_train(instance))
            if i == 700:
                resumed = pickle.loads(pickle.dumps(resumed))
            three.append(resumed.score_then_train(instance))
        name = type(separate).__name__
        assert np.array_equal(block, one), name
        assert np.array_equal(block, two), name
        assert np.array_equal(block, three), name
