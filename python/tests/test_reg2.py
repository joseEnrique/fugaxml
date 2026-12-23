"""SOKNL, SOKNLBT and ShrubsRegressor (block reg2) compared with CapyMOA.

Every number quoted in a comment was measured with CapyMOA 0.15.1; the full
comparison (8 streams, 5 seeds) is in results/ of the reg2 work copy and in
docs/DECISIONS.md.
"""
import importlib
import os
import pickle
import sys

import numpy as np
import pytest

import fugaxml.regressor as rr
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream

sys.path.insert(0, os.path.dirname(__file__))
from test_regtree import make_stream  # noqa: E402


@pytest.fixture(scope="module")
def capymoa():
    """The real CapyMOA modules, or skip."""
    try:
        return {name: importlib.import_module(f"capymoa.{name}") for name in ("stream", "regressor", "evaluation")}
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


def run_ours(make, X, y):
    s = NumpyStream(X, y, target_type="numeric")
    learner = make(s.get_schema())
    res = prequential_evaluation(s, learner, window_size=1000, store_predictions=True)
    return res, np.asarray(res.predictions(), dtype=float), learner


def run_capymoa(capymoa, make, X, y):
    s = capymoa["stream"].NumpyStream(X, y, target_type="numeric")
    res = capymoa["evaluation"].prequential_evaluation(s, make(s.get_schema()), window_size=1000, store_predictions=True)
    return res, np.array([0.0 if p is None else p for p in res.predictions()], dtype=float)


def friedman(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 10))
    y = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4] + rng.normal(size=n)
    return X, y


# ---------------------------------------------------------------------------
# SOKNLBT
# ---------------------------------------------------------------------------

def test_soknlbt_is_the_arffimtdd_tree():
    X, y = make_stream("nonlinear", 3000)
    _, a, _ = run_ours(lambda s: rr.SOKNLBT(s, random_seed=3), X, y)
    _, b, _ = run_ours(lambda s: rr.ARFFIMTDD(s, random_seed=3), X, y)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("stream", ["linear", "abrupt"])
def test_soknlbt_equal_or_better_than_capymoa(capymoa, stream):
    # Measured RMSE, 3000 instances, seed 1: see the printed values.
    X, y = make_stream(stream, 3000)
    ours, _, _ = run_ours(lambda s: rr.SOKNLBT(s, random_seed=1), X, y)
    theirs, _ = run_capymoa(capymoa, lambda s: capymoa["regressor"].SOKNLBT(s, random_seed=1), X, y)
    print(stream, "SOKNLBT rmse ours", ours.cumulative.rmse(), "capymoa", theirs.cumulative.rmse())
    assert ours.cumulative.rmse() <= 1.001 * theirs.cumulative.rmse()


# ---------------------------------------------------------------------------
# SOKNL
# ---------------------------------------------------------------------------

def test_soknl_with_k_equal_to_the_ensemble_is_the_arf_regressor():
    X, y = make_stream("abrupt", 3000)
    _, a, _ = run_ours(lambda s: rr.SOKNL(s, random_seed=4, ensemble_size=8, disable_self_optimising=True, k_value=8), X, y)
    _, b, _ = run_ours(lambda s: rr.AdaptiveRandomForestRegressor(s, random_seed=4, ensemble_size=8), X, y)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_soknl_chooses_k_and_is_close_to_the_forest_mean():
    """Measured RMSE 2.5117 (k = 20 at the end) vs 2.5060 for the ARF: on this
    short stream the k nearest leaves do not help; over 5 seeds of 10 000+
    instances SOKNL was better on 3 streams, equal on 4, 1.3 % worse on one
    (results/summary.md of the reg2 copy)."""
    X, y = friedman(4000)
    res, _, learner = run_ours(lambda s: rr.SOKNL(s, random_seed=1, ensemble_size=20), X, y)
    arf, _, _ = run_ours(lambda s: rr.AdaptiveRandomForestRegressor(s, random_seed=1, ensemble_size=20), X, y)
    info = learner.native.info()
    print("SOKNL", res.cumulative.rmse(), "k", info["k"], "| ARF", arf.cumulative.rmse())
    assert 1 <= info["k"] <= 20
    assert res.cumulative.rmse() < 1.01 * arf.cumulative.rmse()


@pytest.mark.parametrize("stream", ["friedman", "recurring"])
def test_soknl_equal_or_better_than_capymoa(capymoa, stream):
    """10 trees, same tree parameters on both sides (grace 50, confidence
    0.01), mean RMSE of 2 seeds. Measured: friedman 2.403 vs 2.600, recurring
    2.947 vs 4.077 (ours vs CapyMOA)."""
    X, y = friedman(3000) if stream == "friedman" else make_stream(stream, 3000)
    tree = "(SelfOptimisingBaseTree -g 50 -c 0.01)"
    ours, theirs = [], []
    for seed in (1, 2):
        ours.append(run_ours(lambda s: rr.SOKNL(s, random_seed=seed, ensemble_size=10), X, y)[0].cumulative.rmse())
        theirs.append(run_capymoa(capymoa, lambda s: capymoa["regressor"].SOKNL(
            s, random_seed=seed, ensemble_size=10, tree_learner=tree), X, y)[0].cumulative.rmse())
    print(stream, "SOKNL rmse ours", np.mean(ours), "capymoa", np.mean(theirs))
    assert np.mean(ours) <= np.mean(theirs)


def test_soknl_rejects_what_it_does_not_support():
    s = NumpyStream(*make_stream("linear", 10), target_type="numeric").get_schema()
    with pytest.raises(NotImplementedError):
        rr.SOKNL(s, CLI="-s 10")
    with pytest.raises(NotImplementedError):
        rr.SOKNL(s, tree_learner="(SelfOptimisingBaseTree -g 50)")
    with pytest.raises(ValueError):
        rr.SOKNL(s, k_value=0)


# ---------------------------------------------------------------------------
# ShrubsRegressor
# ---------------------------------------------------------------------------

def _patched_capymoa_shrubs():
    """CapyMOA's ShrubsRegressor with its three defects patched (the same
    textual patches as results/shrubs_reference.py of the reg2 copy)."""
    import inspect
    import textwrap

    from capymoa.classifier import _shrubs_ensemble as se
    from capymoa.regressor import ShrubsRegressor

    src = textwrap.dedent(inspect.getsource(se._ShrubEnsembles.train))
    for old, new in (("if self.current_index == self.batch_size - 1:", "if self.current_index == 0:"),
                     ("loss_deriv = 2 * (output - target)\n", "loss_deriv = 2 * (output - target[:, np.newaxis])\n")):
        assert src.count(old) == 1
        src = src.replace(old, new)
    ns = dict(vars(se))
    exec(src, ns)

    class Patched(ShrubsRegressor):
        def __init__(self, schema, **kw):
            super().__init__(schema, **kw)
            self.buffer_target = np.zeros(self.batch_size, dtype=float)

        train = ns["train"]

    return Patched


@pytest.mark.parametrize("stream", ["sin", "step"])
def test_shrubs_is_a_port_of_capymoa(capymoa, stream):
    """Same predictions (1e-5 relative: CapyMOA keeps the tree outputs in
    float32) as CapyMOA's code with its defects patched. One attribute, so
    that no tie between attributes can occur (scikit-learn breaks them with
    its own random order, we with ours). The targets are put in [0, 1] with
    the maximum and then the minimum first, so that our [0, 1] scaling of the
    targets is the identity from the first instance on. Measured largest
    difference over 3000 instances (results/shrubs_port_check.csv of the reg2
    copy, same streams with noise on the step): 1.9e-8 (sin), 3.6e-8 (step)."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, size=(1500, 1))
    y = np.sin(2 * X[:, 0]) * 5 + rng.normal(size=1500) * 0.3 if stream == "sin" else np.where(X[:, 0] > 0.5, 4.0, 1.0)
    y = (y - y.min()) / (y.max() - y.min())
    for pos, k in ((0, int(np.argmax(y))), (1, int(np.argmin(y)))):
        X[[pos, k]] = X[[k, pos]]
        y[[pos, k]] = y[[k, pos]]
    _, ours, _ = run_ours(lambda s: rr.ShrubsRegressor(s), X, y)
    patched = _patched_capymoa_shrubs()
    _, theirs = run_capymoa(capymoa, lambda s: patched(s), X, y)
    np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("stream", ["linear", "nonlinear"])
def test_shrubs_better_than_capymoa(capymoa, stream):
    """Measured RMSE on 2000 instances: see the printed values; on the
    full streams CapyMOA's defects (integer targets, mean-target gradient,
    raw-scale steps) cost 2-3x the RMSE."""
    X, y = make_stream(stream, 2000)
    ours, _, _ = run_ours(lambda s: rr.ShrubsRegressor(s), X, y)
    theirs, _ = run_capymoa(capymoa, lambda s: capymoa["regressor"].ShrubsRegressor(s), X, y)
    print(stream, "Shrubs rmse ours", ours.cumulative.rmse(), "capymoa", theirs.cumulative.rmse())
    assert ours.cumulative.rmse() < theirs.cumulative.rmse()


def test_shrubs_options_and_large_targets():
    DecisionTreeRegressor = pytest.importorskip("sklearn.tree").DecisionTreeRegressor

    X, y = make_stream("linear", 1500)
    s = NumpyStream(X, y, target_type="numeric").get_schema()
    with pytest.raises(NotImplementedError):
        rr.ShrubsRegressor(s, sk_dt=DecisionTreeRegressor(max_features=0.5))
    with pytest.raises(ValueError):
        rr.ShrubsRegressor(s, ensemble_regularizer="L2")
    # Affine changes of the target change nothing (CapyMOA's weights overflow
    # on large targets). Measured largest difference: 8.4e-10 on 3000 rows.
    _, base, _ = run_ours(lambda s: rr.ShrubsRegressor(s, sk_dt=DecisionTreeRegressor(max_depth=3)), X, y)
    _, big, _ = run_ours(lambda s: rr.ShrubsRegressor(s, sk_dt=DecisionTreeRegressor(max_depth=3)), X, y * 1000 + 1e6)
    np.testing.assert_allclose((big[1:] - 1e6) / 1000, base[1:], atol=1e-7)
    for kw in ({"ensemble_regularizer": "L1", "l_ensemble_reg": 0.01}, {"ensemble_regularizer": "L0", "l_ensemble_reg": 0.01},
               {"update_leaves": True, "l_tree_reg": 0.001}, {"ensemble_regularizer": "none", "normalize_weights": False}):
        _, pred, _ = run_ours(lambda s: rr.ShrubsRegressor(s, **kw), X, y)
        assert np.all(np.isfinite(pred)), kw


@pytest.mark.parametrize("make", [lambda s: rr.SOKNL(s, ensemble_size=5), lambda s: rr.ShrubsRegressor(s)])
def test_pickle_round_trip(make, tmp_path):
    X, y = make_stream("nonlinear", 600)
    _, _, learner = run_ours(make, X[:500], y[:500])
    path = tmp_path / "m.pkl"
    learner.save(path)
    other = rr.load(path)
    s = NumpyStream(X[500:], y[500:], target_type="numeric")
    while s.has_more_instances():
        i = s.next_instance()
        assert learner.predict(i) == other.predict(i)
        learner.train(i)
        other.train(i)
    assert pickle.dumps(learner) is not None


def test_shrubs_with_missing_values_and_a_nominal_feature():
    """Two missing values in a row gave a tree a NaN threshold and a recursion without end (the process died)."""
    from fugaxml.core import RegressionInstance
    from fugaxml.regressor import ShrubsRegressor
    from fugaxml.stream import Schema

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = X[:, 0] * 2 + X[:, 1]
    X[:, 4] = rng.integers(0, 3, 300)
    X[rng.random((300, 5)) < 0.1] = np.nan
    schema = Schema(["a", "b", "c", "d", "kind"], None, {"kind": ["x", "y", "z"]}, target_name="t")
    model = ShrubsRegressor(schema)
    for row, target in zip(X, y):
        instance = RegressionInstance.from_array(schema, row, float(target))
        prediction = model.predict(instance)
        model.train(instance)
    assert np.isfinite(prediction)
