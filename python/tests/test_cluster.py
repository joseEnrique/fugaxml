"""Stream clustering (`fugaxml.cluster`, `fugaxml.Clusterer`,
`fugaxml.evaluation.ClusteringEvaluator`), compared with CapyMOA's
`capymoa.cluster` where CapyMOA is usable.

CapyMOA gives no clustering metric, so the comparison scores the clusters
both libraries expose with the same external metric (adjusted Rand index of
assigning the last 1000 points to their nearest center). CapyMOA hands MOA
the class label as one more coordinate; it is fed a constant label here so
that both libraries cluster the same data (see benchmarks/compare_cluster.py
and REPORT.md for the full comparison).
"""
import importlib
import inspect
import pickle

import numpy as np
import pytest

import fugaxml as rs
from fugaxml.cluster import ClusTree, Clustream, Clustream_with_kmeans, ClusteringResult, Denstream_with_dbscan
from fugaxml.evaluation import ClusteringEvaluator
from fugaxml.stream import NumpyStream

CLASSES = [Clustream, Clustream_with_kmeans, ClusTree, Denstream_with_dbscan]


def blobs(n=5000, k=4, std=0.03, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.2, 0.2], [0.8, 0.25], [0.3, 0.8], [0.75, 0.75]])[:k]
    y = rng.integers(0, k, size=n)
    return centers[y] + rng.normal(scale=std, size=(n, 2)), y


@pytest.fixture(scope="module")
def capymoa():
    """The real CapyMOA modules, or skip."""
    try:
        return {name: importlib.import_module(f"capymoa.{name}") for name in ("stream", "cluster", "evaluation")}
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


def nearest_ari(centers, X, y):
    from sklearn.metrics import adjusted_rand_score

    c = np.asarray(centers, dtype=float)
    a = ((X[:, None, :] - c[None, :, :]) ** 2).sum(-1).argmin(1)
    return adjusted_rand_score(y, a)


# ------------------------------------------------------------------ API
def test_native_clusterer_kinds_params_and_errors():
    X, _ = blobs(3000)
    for kind, params, has_macro in [("clustream", {}, False), ("clustream", {"k": 3}, True),
                                    ("denstream", {"epsilon": 0.05}, True), ("clustree", {"max_height": 4}, False)]:
        c = rs.Clusterer(kind, 2, **params)
        assert c.has_macro == has_macro and c.n_features == 2
        snaps = c.learn_snapshots(X, 1000)
        assert [s["instances"] for s in snaps] == [1000, 2000, 3000] and c.n_seen == 3000
        m = snaps[-1]["micro"]
        assert m["centers"].shape == (len(m["weights"]), 2) and len(m["radii"]) == len(m["weights"])
        assert (snaps[-1]["macro"] is not None) == has_macro
        assert c.model_bytes > 0
    with pytest.raises(ValueError, match="unknown clusterer"):
        rs.Clusterer("kmeans", 2)
    with pytest.raises(TypeError, match="unexpected parameter"):
        rs.Clusterer("clustree", 2, k=3)
    with pytest.raises(ValueError):
        rs.Clusterer("clustream", 2, max_num_kernels=1)
    c = rs.Clusterer("clustream", 2)
    with pytest.raises(ValueError, match="finite"):
        c.learn_one(np.array([0.1, np.nan]))
    with pytest.raises(ValueError, match="columns"):
        c.learn(np.zeros((3, 3)))


def test_block_learning_equals_instance_by_instance_and_evaluator():
    X, y = blobs(4000)
    stream = NumpyStream(X, y)
    for cls in CLASSES:
        stream.restart()
        c = cls(stream.get_schema())
        ev = ClusteringEvaluator(update_interval=1000)
        while stream.has_more_instances():
            c.train(stream.next_instance())
            ev.update(c)
        kw = {"k": 5, "seed": 1} if cls is Clustream_with_kmeans else {}
        native = rs.Clusterer(c._kind, 2, **{**c_params(c), **kw})
        snaps = native.learn_snapshots(X, 1000)
        micro = ev.get_measurements()["micro"]
        assert ev.get_instances_seen() == 4000 and ev.get_update_interval() == 1000
        assert len(micro) == 4 and isinstance(micro[0], ClusteringResult)
        np.testing.assert_allclose(np.array(micro[-1].get_centers()), snaps[-1]["micro"]["centers"])
        if c.implements_macro_clusters():
            macro = ev.get_measurements()["macro"][-1]
            np.testing.assert_allclose(np.array(macro.get_centers()), snaps[-1]["macro"]["centers"])
            assert len(macro.get_weights()) == len(macro.get_radii()) == len(macro.get_centers())
        else:
            assert ev.get_measurements()["macro"] == [] and c.get_clustering_result().get_centers() == []
        assert ev.get_clusterer_name() == str(c)


def c_params(c):
    if isinstance(c, Denstream_with_dbscan):
        return dict(epsilon=c.epsilon, beta=c.beta, mu=c.mu, init_points=c.init_points, offline=c.offline_option,
                    lambda_=c.lambda_option, speed=c.speed)
    if isinstance(c, ClusTree):
        return dict(horizon=c.horizon, max_height=c.max_height)
    return dict(time_window=c.time_window, max_num_kernels=c.max_num_kernels, kernel_radi_factor=c.kernel_radi_factor)


def test_labels_are_never_used():
    X, y = blobs(3000)
    other = (y + 1) % 4
    for cls in CLASSES:
        res = []
        for labels in (y, other):
            s = NumpyStream(X, labels)
            c = cls(s.get_schema())
            while s.has_more_instances():
                c.train(s.next_instance())
            res.append((c.get_micro_clustering_result().get_centers(), c.get_clustering_result().get_centers()))
        assert res[0] == res[1]


def test_pickle_round_trip_continues_identically():
    X, _ = blobs(3000)
    for kind, params in [("clustream", {"k": 4}), ("denstream", {}), ("clustree", {})]:
        a = rs.Clusterer(kind, 2, **params)
        a.learn(X[:1500])
        b = pickle.loads(pickle.dumps(a))
        a.learn(X[1500:])
        b.learn(X[1500:])
        np.testing.assert_array_equal(a.micro_clusters()["centers"], b.micro_clusters()["centers"])
        a.reset()
        assert a.n_seen == 0 and len(a.micro_clusters()["weights"]) == 0


def test_unsupported_options_and_schema_required():
    X, y = blobs(100)
    schema = NumpyStream(X, y).get_schema()
    with pytest.raises(NotImplementedError):
        ClusTree(schema, breadth_first_strategy=True)
    with pytest.raises(ValueError):
        Clustream(None)
    assert str(Clustream_with_kmeans(schema)) == "Clustream with KMeans"
    assert str(Denstream_with_dbscan(schema)) == "Denstream with DBSCAN"


def test_kmeans_seed_changes_only_the_offline_step():
    X, _ = blobs(3000, k=4)
    a, b = rs.Clusterer("clustream", 2, k=6, seed=1), rs.Clusterer("clustream", 2, k=6, seed=2)
    a.learn(X)
    b.learn(X)
    np.testing.assert_array_equal(a.micro_clusters()["centers"], b.micro_clusters()["centers"])
    a2 = rs.Clusterer("clustream", 2, k=6, seed=1)
    a2.learn(X)
    np.testing.assert_array_equal(a.macro_clusters()["centers"], a2.macro_clusters()["centers"])


# ------------------------------------------------------------------ against CapyMOA
def test_same_signatures_and_defaults_as_capymoa(capymoa):
    for cls in CLASSES:
        theirs = inspect.signature(getattr(capymoa["cluster"], cls.__name__).__init__).parameters
        ours = inspect.signature(cls.__init__).parameters
        for name, p in theirs.items():
            assert name in ours, (cls.__name__, name)
            assert ours[name].default == p.default, (cls.__name__, name)
        extra = set(ours) - set(theirs)
        assert extra <= {"random_seed"}, (cls.__name__, extra)


def run_capymoa(capymoa, name, X, **kw):
    s = capymoa["stream"].NumpyStream(X, np.zeros(len(X), dtype=int))
    c = getattr(capymoa["cluster"], name)(s.get_schema(), **kw)
    while s.has_more_instances():
        c.train(s.next_instance())
    return c


def test_quality_equal_or_better_than_capymoa(capymoa):
    """ARI of the last 1000 points against their nearest center, one blob
    stream (4 well separated clusters, 6000 points)."""
    X, y = blobs(6000)
    Xw, yw = X[-1000:], y[-1000:]
    cases = [("Clustream_with_kmeans", {"k_option": 4}, "macro"), ("Denstream_with_dbscan", {}, "macro")]
    for name, kw, level in cases:
        theirs = run_capymoa(capymoa, name, X, **kw)
        s = NumpyStream(X, y)
        ours = getattr(importlib.import_module("fugaxml.cluster"), name)(s.get_schema(), **kw)
        while s.has_more_instances():
            ours.train(s.next_instance())
        a_ours = nearest_ari(ours.get_clustering_result().get_centers(), Xw, yw)
        a_theirs = nearest_ari(theirs.get_clustering_result().get_centers(), Xw, yw)
        # measured: 1.0 vs 1.0 for both (ties on this easy stream; the harder
        # streams are in REPORT.md)
        assert a_ours >= a_theirs - 1e-9, (name, a_ours, a_theirs)
        assert a_ours > 0.99, (name, a_ours)


def test_capymoa_uses_the_label_as_a_coordinate(capymoa):
    """Documents CapyMOA's leakage: with the same features, labels drawn at
    random change MOA's DenStream clusters (they are split by label)."""
    X, _ = blobs(3000)
    noise_labels = np.random.default_rng(1).integers(0, 2, size=len(X))
    a = run_capymoa(capymoa, "Denstream_with_dbscan", X)
    s = capymoa["stream"].NumpyStream(X, noise_labels)
    b = capymoa["cluster"].Denstream_with_dbscan(s.get_schema())
    while s.has_more_instances():
        b.train(s.next_instance())
    assert len(a.get_clustering_result().get_centers()) != len(b.get_clustering_result().get_centers())
