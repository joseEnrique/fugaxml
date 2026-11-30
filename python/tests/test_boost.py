"""Gradient-based tree learners: StochasticGradientTree (classifier and
regressor), StreamingGradientBoostedTrees and StreamingGradientBoostedRegression.

Where CapyMOA is installed (and a JVM is available) the same streams are run
through CapyMOA and the results compared: "equal or better" (see REPORT.md /
docs/DECISIONS.md for the measured tables). Every tolerance states the value
it was set from.
"""
import importlib
import inspect
import os
from pathlib import Path

import numpy as np
import pytest

import fugaxml as rs
import fugaxml.classifier as rc
import fugaxml.regressor as rr
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream, stream_from_file

ROOT = Path(__file__).resolve().parents[2]
DATA = [Path(os.environ.get("R", ROOT)) / "benchmarks" / "data", ROOT / "benchmarks" / "data", ROOT.parents[1] / "benchmarks" / "data"]


def data_file(rel):
    for d in DATA:
        if (d / rel).exists():
            return str(d / rel)
    pytest.skip(f"data set {rel} not found")


@pytest.fixture(scope="module")
def capymoa():
    """The real CapyMOA modules, or skip."""
    try:
        return {name: importlib.import_module(f"capymoa.{name}") for name in ("stream", "classifier", "regressor", "evaluation")}
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


def sea_xy(n=12000, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, size=(n, 3))
    theta = np.where(np.arange(n) < n // 2, 8.0, 9.5)
    y = (X[:, 0] + X[:, 1] <= theta).astype(int)
    flip = rng.uniform(size=n) < noise
    return X, np.where(flip, 1 - y, y)


def friedman_xy(n=8000, seed=0, drift=False):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(n, 10))
    a = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    if drift:
        b = 10 * np.sin(np.pi * X[:, 5] * X[:, 6]) + 20 * (X[:, 7] - 0.5) ** 2 + 10 * X[:, 8] + 5 * X[:, 9]
        a = np.where(np.arange(n) < n // 2, a, b)
    return X, a + rng.normal(size=n)


def run(mod_stream, mod_learner, mod_eval, cls, make_stream, n=None, **kw):
    stream = make_stream(mod_stream)
    learner = getattr(mod_learner, cls)(stream.get_schema(), **kw)
    res = mod_eval.prequential_evaluation(stream, learner, max_instances=n, window_size=1000, store_predictions=True)
    return res, learner


def both(capymoa, task, cls, make_stream, n=None, **kw):
    mods = "classifier" if task == "clf" else "regressor"
    import fugaxml.stream as rst
    import fugaxml.evaluation as rev

    theirs, _ = run(capymoa["stream"], capymoa[mods], capymoa["evaluation"], cls, make_stream, n, **kw)
    ours, learner = run(rst, rc if task == "clf" else rr, rev, cls, make_stream, n, **kw)
    return ours, theirs, learner


# ------------------------------------------------------------------ API
@pytest.mark.parametrize("module,cls", [
    ("classifier", "StochasticGradientTree"), ("regressor", "StochasticGradientTree"),
    ("classifier", "StreamingGradientBoostedTrees"), ("regressor", "StreamingGradientBoostedRegression"),
])
def test_signatures_match_capymoa(module, cls):
    try:
        theirs = getattr(importlib.import_module(f"capymoa.{module}"), cls)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"CapyMOA not usable here: {e}")
    ours = getattr(rc if module == "classifier" else rr, cls)
    pt = inspect.signature(theirs.__init__).parameters
    po = inspect.signature(ours.__init__).parameters
    assert list(pt) == list(po)
    for name, p in pt.items():
        if name not in ("self", "schema"):  # ours defaults schema to None, as every fugaxml wrapper
            assert po[name].default == p.default, name


def test_unsupported_options_raise():
    X, y = sea_xy(100)
    s = NumpyStream(X, y, target_type="categorical").get_schema()
    with pytest.raises(NotImplementedError):
        rc.StochasticGradientTree(s, split_test="FTest")
    with pytest.raises(NotImplementedError):
        rc.StreamingGradientBoostedTrees(s, use_squared_loss=True)
    with pytest.raises(NotImplementedError):
        rc.StreamingGradientBoostedTrees(s, base_learner="meta.AdaptiveRandomForestRegressor -s 10")
    with pytest.raises(NotImplementedError):
        rc.StreamingGradientBoostedTrees(s, base_learner="trees.FIMTDD -s SDRSplitCriterion")
    with pytest.raises(NotImplementedError):
        rc.StreamingGradientBoostedTrees(s, base_learner="trees.FIMTDD -z 3")


def test_base_learner_command_lines():
    from fugaxml.regressor import _parse_moa_learner

    assert _parse_moa_learner("trees.FIMTDD -s VarianceReductionSplitCriterion -g 25 -c 0.05 -e -p") == (
        "fimtdd", dict(grace_period=25, split_confidence=0.05, regression_tree=True, learning_ratio_const=True), None)
    kind, params, bag = _parse_moa_learner("meta.OzaBag -s 10 -l (trees.FIMTDD -s VarianceReductionSplitCriterion -g 50 -c 0.01 -e)")
    assert (kind, bag) == ("bagged_fimtdd", 10) and params["grace_period"] == 50 and params["regression_tree"]
    assert _parse_moa_learner("trees.StochasticGradientTree -G 50 -L 0.5 -R") == (
        "sgt", dict(grace_period=50, lambda_=0.5, disable_resplits=True), None)


@pytest.mark.parametrize("make", [
    lambda s: rc.StochasticGradientTree(s, warm_start=200, grace_period=50),
    lambda s: rc.StreamingGradientBoostedTrees(s, boosting_iterations=5, random_seed=3),
    lambda s: rc.StreamingGradientBoostedTrees(s, boosting_iterations=3, base_learner="trees.StochasticGradientTree -W 100 -G 50"),
])
def test_classifiers_fast_slow_paths_and_pickle(make, tmp_path):
    X, y = sea_xy(2500)
    stream = NumpyStream(X, y, target_type="categorical")
    fast = prequential_evaluation(stream, make(stream.get_schema()), window_size=500, store_predictions=True)
    slow = prequential_evaluation(stream, make(stream.get_schema()), window_size=500, store_predictions=True, optimise=False)
    # the slow path answers None before any training, the fast path class 0
    assert slow.predictions()[0] is None
    assert list(fast.predictions())[1:] == list(slow.predictions())[1:]
    learner = make(stream.get_schema())
    rows = list(NumpyStream(X[:600], y[:600], target_type="categorical"))
    assert learner.predict(rows[0]) is None
    for inst in rows:
        learner.train(inst)
    learner.save(tmp_path / "m.pkl")
    again = rc.load(tmp_path / "m.pkl")
    for inst in rows[:50]:
        np.testing.assert_array_equal(learner.predict_proba(inst), again.predict_proba(inst))
    again2 = rs.from_bytes(learner.native.to_bytes())
    np.testing.assert_array_equal(again2.predict_proba_one(rows[0].x), learner.predict_proba(rows[0]))


@pytest.mark.parametrize("make", [
    lambda s: rr.StochasticGradientTree(s, warm_start=200, grace_period=50),
    lambda s: rr.StreamingGradientBoostedRegression(s, boosting_iterations=3, random_seed=2),
])
def test_regressors_fast_slow_paths_and_pickle(make, tmp_path):
    X, y = friedman_xy(1500)
    stream = NumpyStream(X, y, target_type="numeric")
    fast = prequential_evaluation(stream, make(stream.get_schema()), window_size=500, store_predictions=True)
    slow = prequential_evaluation(stream, make(stream.get_schema()), window_size=500, store_predictions=True, optimise=False)
    np.testing.assert_array_equal(fast.predictions(), slow.predictions())
    learner = make(stream.get_schema())
    rows = list(NumpyStream(X[:600], y[:600], target_type="numeric"))
    for inst in rows:
        learner.train(inst)
    learner.save(tmp_path / "r.pkl")
    again = rr.load(tmp_path / "r.pkl")
    for inst in rows[:50]:
        assert learner.predict(inst) == again.predict(inst)


def test_sgbt_seed_controls_the_result():
    X, y = sea_xy(3000)
    stream = NumpyStream(X, y, target_type="categorical")
    preds = [
        list(prequential_evaluation(stream, rc.StreamingGradientBoostedTrees(stream.get_schema(), boosting_iterations=5, random_seed=s),
                                    store_predictions=True).predictions())
        for s in (1, 1, 2)
    ]
    assert preds[0] == preds[1] and preds[0] != preds[2]


def test_sgbt_prediction_includes_the_learning_rate():
    """One tree, one class-1 instance: the tree learns the Newton step 2, and
    the score is lr * 2 (MOA reports 2 whatever the learning rate)."""
    X = np.array([[0.1, 0.2], [0.3, 0.1]])
    s = NumpyStream(X, np.array([1, 0]), target_type="categorical")
    m = rc.StreamingGradientBoostedTrees(s.get_schema(), boosting_iterations=1, learning_rate=0.5, percentage_of_features=100)
    inst = next(iter(s))
    m.train(inst)
    p = m.predict_proba(inst)
    assert p[1] == pytest.approx(1 / (1 + np.exp(-1.0)))


# ------------------------------------------------------------------ equal or better than CapyMOA
# Stochastic Gradient Tree classifier (deterministic, one run). Measured
# accuracy (ours, CapyMOA): see SGT_CLF below; the full 50 000-row table is in
# results/sgt.csv.
# Not everywhere: on airlines (50 000 rows) ours is worse, 66.35 vs 66.95, and
# on the first 20 000 rows of covtype too, 55.07 vs 55.69 (REPORT.md).
SGT_CLF = [
    ("sea.arff", 20000),               # measured: 84.03 vs 83.37
    ("mixed.arff", 20000),             # measured: 85.91 vs 53.70 (MOA shares one discretiser between attributes)
    ("real/electricity.arff", 20000),  # measured: 76.57 vs 71.59
    ("real/covtype.arff", 50000),      # measured: 74.81 vs 74.04
]


@pytest.mark.parametrize("rel,n", SGT_CLF)
def test_sgt_classifier_equal_or_better_than_capymoa(capymoa, rel, n):
    path = data_file(rel)
    ours, theirs, learner = both(capymoa, "clf", "StochasticGradientTree", lambda m: m.stream_from_file(path), n)
    print(rel, "ours", ours.cumulative.accuracy(), "capymoa", theirs.cumulative.accuracy())
    assert ours.cumulative.accuracy() >= theirs.cumulative.accuracy()
    assert ours.cumulative.kappa() >= theirs.cumulative.kappa()
    assert learner.native.node_counts[0] > 1


def test_sgt_classifier_synthetic_equal_or_better(capymoa):
    """SEA-like stream with an abrupt change. Measured: 79.61 vs 77.56."""
    X, y = sea_xy(12000)
    ours, theirs, _ = both(capymoa, "clf", "StochasticGradientTree", lambda m: m.NumpyStream(X, y, target_type="categorical"))
    print("sea-like ours", ours.cumulative.accuracy(), "capymoa", theirs.cumulative.accuracy())
    assert ours.cumulative.accuracy() >= theirs.cumulative.accuracy()


@pytest.mark.parametrize("drift", [False, True])
def test_sgt_regressor_equal_or_better_than_capymoa(capymoa, drift):
    """Measured RMSE (ours, CapyMOA), 8000 rows, seed 0: friedman 6.676 vs
    6.694; with an abrupt change 7.342 vs 7.396."""
    X, y = friedman_xy(8000, 0, drift)
    ours, theirs, _ = both(capymoa, "reg", "StochasticGradientTree", lambda m: m.NumpyStream(X, y, target_type="numeric"))
    print("drift" if drift else "friedman", "ours", ours.cumulative.rmse(), "capymoa", theirs.cumulative.rmse())
    assert ours.cumulative.rmse() <= theirs.cumulative.rmse()


def test_sgbt_equal_or_better_than_capymoa_all_features(capymoa):
    """With every attribute in every learner a binary SGBT has no randomness
    left. SEA-like stream, 6000 rows, 20 iterations. Measured: 84.22 vs 83.65.
    (With feature subsets the result depends mostly on how many learners get
    the informative attributes; see results/sgbt10.csv.)"""
    X, y = sea_xy(6000)
    kw = dict(percentage_of_features=100, boosting_iterations=20)
    ours, theirs, _ = both(capymoa, "clf", "StreamingGradientBoostedTrees", lambda m: m.NumpyStream(X, y, target_type="categorical"), **kw)
    print("sgbt ours", ours.cumulative.accuracy(), "capymoa", theirs.cumulative.accuracy())
    assert ours.cumulative.accuracy() >= theirs.cumulative.accuracy()


@pytest.mark.parametrize("drift", [False, True])
def test_sgbr_equal_or_better_than_capymoa(capymoa, drift):
    """Defaults (10 iterations of OzaBag of 10 FIMT-DD), 4000 rows, mean RMSE of
    seeds 1 and 2. Measured: friedman 1.968 vs 2.219; with an abrupt change
    2.677 vs 2.897."""
    X, y = friedman_xy(4000, 0, drift)
    o, t = [], []
    for seed in (1, 2):
        ours, theirs, _ = both(capymoa, "reg", "StreamingGradientBoostedRegression",
                               lambda m: m.NumpyStream(X, y, target_type="numeric"), random_seed=seed)
        o.append(ours.cumulative.rmse())
        t.append(theirs.cumulative.rmse())
    print("sgbr", drift, "ours", o, "capymoa", t)
    assert np.mean(o) <= np.mean(t)
