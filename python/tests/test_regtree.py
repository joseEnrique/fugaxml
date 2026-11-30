"""Tree-based regressors (FIMTDD, ARFFIMTDD, ORTO, AdaptiveRandomForestRegressor)
compared with CapyMOA where it is installed.

Every number quoted in a comment was measured with CapyMOA 0.15.1.
"""
import importlib

import numpy as np
import pytest

import fugaxml as rs
import fugaxml.regressor as rr
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream


@pytest.fixture(scope="module")
def capymoa():
    """The real CapyMOA modules, or skip."""
    try:
        return {name: importlib.import_module(f"capymoa.{name}") for name in ("stream", "regressor", "evaluation")}
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


def make_stream(name, n, seed=0):
    rng = np.random.default_rng(seed)
    if name == "linear":
        X = rng.normal(size=(n, 5))
        y = 3 * X[:, 0] - 2 * X[:, 1] + X[:, 2] + rng.normal(size=n) * 0.1 + 10
    elif name == "nonlinear":
        X = rng.uniform(-2, 2, size=(n, 6))
        y = np.sin(3 * X[:, 0]) * 4 + X[:, 1] ** 2 * 3 + np.where(X[:, 2] > 0.5, 6, 0) * X[:, 3] + rng.normal(size=n) * 0.3
    elif name == "abrupt":  # one abrupt change in the middle; the mean target goes down
        X = rng.uniform(0, 1, size=(n, 5))
        before = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
        after = -15 * X[:, 0] + np.where(X[:, 1] > 0.5, 30, -10) + 8 * X[:, 4] ** 2
        y = np.where(np.arange(n) < n // 2, before, after) + rng.normal(size=n)
    elif name == "abrupt_up":  # the same stream backwards: the mean target goes up
        X, y = make_stream("abrupt", n, seed)
        X, y = X[::-1], y[::-1]
    elif name == "recurring":  # three concepts in turns of 1500 instances, target far from 0
        X = rng.uniform(-1, 1, size=(n, 5))
        t = (np.arange(n) // 1500) % 3
        y = np.where(X[:, 0] > 0, 8, -8) + 3 * X[:, 1] + 50 + rng.normal(size=n) * 0.5 + np.select(
            [t == 0, t == 1, t == 2],
            [np.where(X[:, 2] > 0.2, 10, 0), np.where(X[:, 2] > 0.2, -10, 5) * (X[:, 0] > 0), 6 * X[:, 3] * (X[:, 0] <= 0)],
        )
    elif name == "discrete":  # few distinct values: ties between cut points
        X = np.round(rng.normal(size=(n, 4)), 1)
        y = np.round(X[:, 0] * 2 + np.where(X[:, 1] > 0, 3, 0))
    else:
        raise KeyError(name)
    return np.ascontiguousarray(X), np.ascontiguousarray(y, dtype=float)


def run_capymoa(capymoa, cls, X, y, **kw):
    stream = capymoa["stream"].NumpyStream(X, y, target_type="numeric")
    learner = getattr(capymoa["regressor"], cls)(stream.get_schema(), **kw)
    res = capymoa["evaluation"].prequential_evaluation(stream, learner, window_size=1000, store_predictions=True)
    return res, np.array([0.0 if p is None else p for p in res.predictions()], dtype=float)


def run_ours(cls, X, y, **kw):
    stream = NumpyStream(X, y, target_type="numeric")
    learner = getattr(rr, cls)(stream.get_schema(), **kw)
    return prequential_evaluation(stream, learner, window_size=1000, store_predictions=True), learner


# Aggressive settings make alternate subtrees appear, win and expire often.
AGGRESSIVE = dict(page_hinckley_threshold=1, alternate_tree_t_min=5, alternate_tree_time=60, grace_period=40,
                  split_confidence=0.05, tie_threshold=0.1)
CASES = [
    # Measured cumulative RMSE, CapyMOA -> ours (default), in this order:
    # 1.2720 -> 1.2720, 4.8256 -> 4.8256, 7.4390 -> 7.4390, 5.3310 -> 5.3310,
    # 0.7640 -> 0.7640, 7.5022 -> 7.3913, 10.2048 -> 7.5088, 5.5811 -> 5.5681,
    # 11.3042 -> 3.9875, 4.0238 -> 4.0238, 4.6783 -> 4.6553, 5.8782 -> 5.8049,
    # 11.4587 -> 4.1646, 6.3866 -> 5.7982, 0.5137 -> 0.4436 (worst ratio 1.0000).
    ("FIMTDD", "linear", {}),
    ("FIMTDD", "nonlinear", {}),
    ("FIMTDD", "abrupt", {}),
    ("FIMTDD", "recurring", {}),
    ("FIMTDD", "discrete", {}),
    ("FIMTDD", "recurring", AGGRESSIVE),
    ("FIMTDD", "abrupt", AGGRESSIVE),
    ("FIMTDD", "abrupt", dict(page_hinckley_threshold=5, alternate_tree_t_min=50, alternate_tree_time=400, grace_period=100)),
    ("FIMTDD", "recurring", dict(regression_tree=True, **AGGRESSIVE)),
    ("FIMTDD", "nonlinear", dict(learning_ratio_const=True, learning_ratio=0.05, random_seed=7, split_confidence=0.01)),
    ("ARFFIMTDD", "nonlinear", {}),
    ("ARFFIMTDD", "abrupt", {}),
    ("ARFFIMTDD", "recurring", dict(subspace_size_size=3, **AGGRESSIVE)),
    ("ARFFIMTDD", "abrupt", dict(subspace_size_size=3, grace_period=50, split_confidence=0.01, page_hinckley_threshold=10,
                                 alternate_tree_t_min=50, alternate_tree_time=500, random_seed=5)),
    ("ARFFIMTDD", "discrete", dict(subspace_size_size=4, grace_period=50, split_confidence=0.01)),
]


@pytest.mark.parametrize("cls,stream,kw", CASES)
def test_trees_equal_or_better_than_capymoa(capymoa, cls, stream, kw):
    """FIMTDD and ARFFIMTDD with their defaults are at least as accurate as
    CapyMOA's (cumulative RMSE, 9000 instances). On streams without change
    alarms FIMTDD is identical; with alarms the corrected defects of MOA's
    implementation make it better (measured values next to `CASES`). The
    tolerance (0.1 %) only absorbs rounding: the worst measured ratio is 1.0000."""
    X, y = make_stream(stream, 9000)
    theirs, _ = run_capymoa(capymoa, cls, X, y, **kw)
    ours, learner = run_ours(cls, X, y, **kw)
    print(f"{cls} {stream}: capymoa rmse {theirs.cumulative.rmse():.4f} ours {ours.cumulative.rmse():.4f}")
    assert ours.cumulative.rmse() <= 1.001 * theirs.cumulative.rmse()
    info = learner.native.info()
    assert info["splits"] >= 1 or stream == "abrupt", info


def test_default_fimtdd_differs_from_moa_only_through_the_documented_fixes(capymoa):
    """Without change alarms the default tree (MOA's defects corrected) is
    still identical to CapyMOA; on a stream with changes and a target far
    from 0 it is not, and it is not worse."""
    X, y = make_stream("nonlinear", 6000)
    _, t_pred = run_capymoa(capymoa, "FIMTDD", X, y)
    ours, _ = run_ours("FIMTDD", X, y)
    np.testing.assert_allclose(ours.predictions(), t_pred, rtol=1e-9, atol=1e-9)

    # Measured: RMSE 7.2646 (ours, default) against 7.2733 (CapyMOA).
    X, y = make_stream("abrupt", 10000)
    theirs, t_pred = run_capymoa(capymoa, "FIMTDD", X, y)
    ours, _ = run_ours("FIMTDD", X, y)
    print("FIMTDD abrupt: capymoa rmse", theirs.cumulative.rmse(), "ours (default)", ours.cumulative.rmse())
    assert not np.allclose(ours.predictions(), t_pred)
    assert ours.cumulative.rmse() < 1.01 * theirs.cumulative.rmse()


def test_orto_follows_the_paper_not_moa(capymoa):
    """MOA's ORTO is defective: an instance that reaches an option node is
    predicted as 0, and its R2 is negative on every stream we tried. Ours
    implements the paper, so it is compared with FIMT-DD instead.

    Measured on this stream (10 000 instances): CapyMOA ORTO RMSE 7.47,
    R2 -0.44, 98.0 % of the predictions exactly 0; CapyMOA FIMTDD RMSE 4.65,
    R2 0.443; ours ORTO RMSE 4.58, R2 0.460 (3 option nodes, 4 trees)."""
    X, y = make_stream("nonlinear", 10000)
    moa_orto, moa_pred = run_capymoa(capymoa, "ORTO", X, y)
    moa_fimtdd, _ = run_capymoa(capymoa, "FIMTDD", X, y)
    ours, learner = run_ours("ORTO", X, y)
    info = learner.native.info()
    print("ORTO: capymoa", moa_orto.cumulative.rmse(), moa_orto.cumulative.r2(), "zeros", np.mean(moa_pred == 0.0),
          "| capymoa FIMTDD", moa_fimtdd.cumulative.rmse(), "| ours", ours.cumulative.rmse(), ours.cumulative.r2(), info)
    # If these two fail, MOA's ORTO has been repaired and the comparison should be redone.
    assert np.mean(moa_pred == 0.0) > 0.9
    assert moa_orto.cumulative.r2() < 0
    assert info["options"] >= 1 and 2 <= info["trees"] <= 10
    assert np.mean(np.array(ours.predictions()) == 0.0) < 0.001
    assert ours.cumulative.rmse() < 1.02 * moa_fimtdd.cumulative.rmse()
    best, _ = run_ours("ORTO", X, y, option_aggregation="best_tree")
    assert best.cumulative.r2() > 0.35  # measured: 0.421
    # With a single tree allowed it is FIMT-DD.
    single, _ = run_ours("ORTO", X, y, max_trees=1)
    plain, _ = run_ours("FIMTDD", X, y)
    np.testing.assert_array_equal(single.predictions(), plain.predictions())


@pytest.mark.parametrize("cls,kw", [("FIMTDD", {}), ("ORTO", {}), ("ARFFIMTDD", {"subspace_size_size": 3}),
                                    ("AdaptiveRandomForestRegressor", {"ensemble_size": 5})])
def test_fast_and_slow_paths_agree_and_pickle(cls, kw, tmp_path):
    X, y = make_stream("abrupt", 2500)
    stream = NumpyStream(X, y, target_type="numeric")
    make = lambda: getattr(rr, cls)(stream.get_schema(), **kw)  # noqa: E731
    fast = prequential_evaluation(stream, make(), window_size=500, store_predictions=True)
    slow = prequential_evaluation(stream, make(), window_size=500, store_predictions=True, optimise=False)
    np.testing.assert_array_equal(fast.predictions(), slow.predictions())
    assert fast.cumulative.metrics() == slow.cumulative.metrics()

    learner = make()
    rows = list(NumpyStream(X[:1500], y[:1500], target_type="numeric"))
    assert learner.predict(rows[0]) == 0.0
    for inst in rows:
        learner.train(inst)
    learner.save(tmp_path / "r.pkl")
    again = rr.load(tmp_path / "r.pkl")
    for inst in rows[:50]:
        assert learner.predict(inst) == again.predict(inst)
        again.train(inst)
        learner.train(inst)
    assert learner.predict(rows[60]) == again.predict(rows[60])
    assert learner.native.info() == again.native.info()


def test_api_errors_and_missing_values():
    X, y = make_stream("linear", 600)
    schema = NumpyStream(X, y, target_type="numeric").get_schema()
    for cls in (rr.FIMTDD, rr.ORTO, rr.ARFFIMTDD):
        with pytest.raises(NotImplementedError, match="split_criterion"):
            cls(schema, split_criterion="InfoGainSplitCriterion")
        with pytest.raises(ValueError):
            cls(schema, grace_period=0)
    with pytest.raises(ValueError, match="option_aggregation"):
        rr.ORTO(schema, option_aggregation="median")
    with pytest.raises(ValueError):
        rr.ORTO(schema, max_trees=0)
    with pytest.raises(NotImplementedError):
        rr.AdaptiveRandomForestRegressor(schema, tree_learner=rr.FIMTDD(schema))
    with pytest.raises(ValueError, match="max_features"):
        rr.AdaptiveRandomForestRegressor(schema, max_features=1.5)
    with pytest.raises(TypeError):
        rs.Regressor("fimtdd", 3, k=3)
    forest = rr.AdaptiveRandomForestRegressor(schema, ensemble_size=3, max_features="sqrt",
                                              tree_learner=rr.ARFFIMTDD(schema, grace_period=30))
    assert forest.native.info()["subspace_size"] == 3  # round(sqrt(5)) + 1
    assert rr.AdaptiveRandomForestRegressor(schema, ensemble_size=2, max_features=2).native.info()["subspace_size"] == 2

    # MOA's FIMTDD throws on missing values; ours keeps predicting.
    Xm = X.copy()
    Xm[np.random.default_rng(1).random(X.shape) < 0.2] = np.nan
    for cls in ("FIMTDD", "ORTO", "ARFFIMTDD", "AdaptiveRandomForestRegressor"):
        res, _ = run_ours(cls, Xm, y, **({"ensemble_size": 3} if cls.startswith("Adaptive") else {}))
        assert np.isfinite(res.predictions()).all(), cls


FOREST_SEEDS = (1, 2, 3, 4, 5)


def _forest_runs(run, X, y, **kw):
    out = [run("AdaptiveRandomForestRegressor", X, y, ensemble_size=20, random_seed=seed, **kw)[0] for seed in FOREST_SEEDS]
    return np.array([r.cumulative.rmse() for r in out]), np.array([r.cumulative.r2() for r in out])


@pytest.mark.parametrize("stream,kw", [
    ("nonlinear", {}),
    ("abrupt_up", {}),
    ("abrupt", {"max_features": 2, "lambda_param": 3.0}),
    ("recurring", {"disable_background_learner": True}),
    ("abrupt_up", {"disable_drift_detection": True, "max_features": "sqrt"}),
])
def test_forest_equal_or_better_than_capymoa(capymoa, stream, kw):
    """The default forest against CapyMOA's, mean cumulative RMSE over seeds
    1 and 2 (10 trees, 4000 instances). Measured, CapyMOA -> ours:
    nonlinear 4.0404 -> 3.5176; abrupt_up 7.9799 -> 5.6746; abrupt
    (max_features 2, lambda 3) 8.0123 -> 5.4177; recurring without background
    learner 9.3026 -> 3.3618; abrupt_up without drift detection, sqrt
    features 8.4955 -> 6.9594 (worst ratio 0.871)."""
    X, y = make_stream(stream, 4000)
    t_rmse, o_rmse = [], []
    for seed in (1, 2):
        theirs, _ = run_capymoa(capymoa, "AdaptiveRandomForestRegressor", X, y, ensemble_size=10, random_seed=seed, **kw)
        ours, _ = run_ours("AdaptiveRandomForestRegressor", X, y, ensemble_size=10, random_seed=seed, **kw)
        t_rmse.append(theirs.cumulative.rmse())
        o_rmse.append(ours.cumulative.rmse())
    print(f"forest {stream} {kw}: capymoa {np.mean(t_rmse):.4f} ours {np.mean(o_rmse):.4f}")
    assert np.mean(o_rmse) <= np.mean(t_rmse)


def test_default_forest_against_capymoa_over_seeds(capymoa):
    """The default forest (MOA's defects corrected) is randomised
    differently, so it is compared over 5 seeds (20 trees, 5000 instances).

    Measured, mean RMSE (standard deviation over the seeds) / mean R2:
    nonlinear: CapyMOA 3.8355 (0.0748) / 0.6315, ours 3.2279 (0.0906) / 0.7389;
    abrupt:    CapyMOA 6.0255 (0.1833) / 0.8536, ours 3.9922 (0.0953) / 0.9358.
    The test asserts that our worst seed beats CapyMOA's best one."""
    for stream in ("nonlinear", "abrupt"):
        X, y = make_stream(stream, 5000)
        t_rmse, t_r2 = _forest_runs(lambda *a, **k: run_capymoa(capymoa, *a, **k), X, y)
        o_rmse, o_r2 = _forest_runs(run_ours, X, y)
        print(f"forest {stream}: capymoa rmse {t_rmse.mean():.4f} sd {t_rmse.std(ddof=1):.4f} r2 {t_r2.mean():.4f} | "
              f"ours rmse {o_rmse.mean():.4f} sd {o_rmse.std(ddof=1):.4f} r2 {o_r2.mean():.4f}")
        assert o_rmse.max() < t_rmse.min(), (stream, o_rmse, t_rmse)
