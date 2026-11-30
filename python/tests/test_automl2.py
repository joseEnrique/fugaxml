"""Tests of the automl2 additions: AdaptiveModelSelectionClassifier and the
AutoML regressors (SuccessiveHalvingRegressor, BanditRegressor,
AdaptiveModelSelectionRegressor).

CapyMOA has no regression AutoML; where CapyMOA is installed, its own
Python SuccessiveHalving / Bandit code is run over fugaxml regressors
with an evaluator whose score is -RMSE, and must give exactly the same
predictions as the Rust regression selectors.
"""
import importlib
import os
import pickle

import numpy as np
import pytest

from fugaxml import regressor as reg
from fugaxml.automl import (
    AdaptiveModelSelectionClassifier,
    AdaptiveModelSelectionRegressor,
    BanditRegressor,
    EpsilonGreedy,
    SuccessiveHalvingClassifier,
    SuccessiveHalvingRegressor,
)
from fugaxml.classifier import HoeffdingAdaptiveTree, HoeffdingTree, NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream, stream_from_file

ELEC = os.path.join(os.environ.get("R", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "benchmarks/data/real/electricity.arff")


@pytest.fixture(scope="module")
def capymoa():
    """The real CapyMOA modules, or skip."""
    try:
        return {name: importlib.import_module(f"capymoa.{name}") for name in ("stream", "automl")}
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


@pytest.fixture(scope="module")
def elec():
    if not os.path.exists(ELEC):
        pytest.skip("electricity.arff not available")
    return stream_from_file(ELEC)


def ht_pool(schema):
    pool = [NaiveBayes(schema=schema), HoeffdingAdaptiveTree(schema=schema)]
    pool += [HoeffdingTree(schema=schema, grace_period=g, confidence=c) for g in (50, 200) for c in (0.001, 0.1)]
    return pool


def per_instance(stream, learner, n):
    stream.restart()
    out = []
    for _ in range(n):
        inst = stream.next_instance()
        p = learner.predict(inst)
        out.append(0 if p is None else p)
        learner.train(inst)
    return np.array(out)


def fast(stream, learner, n):
    r = prequential_evaluation(stream, learner, max_instances=n, window_size=1000, store_predictions=True)
    return np.array(r.predictions()), r


# ----------------------------------------------------------------- classification
def test_adaptive_classifier_fast_path_instance_api_threads(elec):
    s = elec.get_schema()
    kw = dict(window_size=300, top_m=1, reset_worst=2, drift_delta=0.002)
    a = AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s), **kw)
    b = AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s), **kw)
    c = AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s), number_of_jobs=4, **kw)
    expected = per_instance(elec, a, 6000)
    got, _ = fast(elec, b, 6000)
    assert np.array_equal(got, expected)
    assert np.array_equal(fast(elec, c, 6000)[0], expected)
    ia, ic = a.get_model_info(), c.get_model_info()
    assert ia["drift_points"] == ic["drift_points"] and ia["n_drifts"] >= 1
    assert ia["n_resets"] == 2 * ia["n_drifts"]
    assert ia["instances_seen"] == 6000


def test_adaptive_classifier_combination_and_metrics(elec):
    s = elec.get_schema()
    for metric in ("accuracy", "kappa", "kappa_t", "kappa_m", "f1_score", "precision", "recall"):
        m = AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s), top_m=3, metric=metric)
        got, r = fast(elec, m, 3000)
        info = m.get_model_info()
        assert info["metric"] == metric and len(info["model_performances"]) == 6
        # The selector's own running accuracy is the evaluation's accuracy.
        assert info["accuracy"] == pytest.approx(r.cumulative.accuracy(), abs=1e-9)
    with pytest.raises(ValueError):
        AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s), metric="auc")
    with pytest.raises(ValueError):
        AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s), top_m=0)
    # Vote sizes above the pool size (6) are clamped; one window x one size = a fixed policy.
    m = AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s), top_m=[1, 7], window_size=500)
    assert m.get_model_info()["policies"] == [(500, 1), (500, 6)]
    with pytest.raises(ValueError):
        AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s), drift_delta=2.0)


def test_adaptive_classifier_pickle_mid_stream_and_copies(elec):
    s = elec.get_schema()
    m = AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s), top_m=2)
    elec.restart()
    for _ in range(1500):
        m.train(elec.next_instance())
    m2 = pickle.loads(pickle.dumps(m))
    rest = [elec.next_instance() for _ in range(1500)]
    p1, p2 = [], []
    for inst in rest:
        p1.append(m.predict(inst))
        m.train(inst)
        p2.append(m2.predict(inst))
        m2.train(inst)
    assert p1 == p2
    best = m.best_model
    assert type(best) is type(m.models[m.get_model_info()["best_model_index"]])
    best.train(rest[0])  # a copy: training it does not change the selector
    assert m.get_model_info() == m2.get_model_info()


def test_adaptive_classifier_not_worse_than_successive_halving_on_electricity(elec):
    """Electricity, 8 000 rows, the 6-model pool. Measured: AMS (defaults)
    89.75 %, fixed policy (window 1000, top_m 1) 88.75 %, fixed (1000, 3)
    89.4125 %, SuccessiveHalving (budget 8000) 85.425 %, best single
    (HoeffdingAdaptiveTree) 88.05 %."""
    s = elec.get_schema()
    ams = fast(elec, AdaptiveModelSelectionClassifier(schema=s, base_classifiers=ht_pool(s)), 8000)[1]
    sh = fast(elec, SuccessiveHalvingClassifier(schema=s, base_classifiers=ht_pool(s), budget=8000), 8000)[1]
    assert ams.cumulative.accuracy() >= sh.cumulative.accuracy()


# ----------------------------------------------------------------- regression
def friedman(n=3000, seed=3, drift_at=None):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 5))
    y = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    if drift_at is not None:
        Xp = X[drift_at:]
        y[drift_at:] = 10 * np.sin(np.pi * Xp[:, 3] * Xp[:, 4]) + 20 * (Xp[:, 1] - 0.5) ** 2 + 10 * Xp[:, 0] + 5 * Xp[:, 2]
    y = y + rng.normal(size=n)
    return NumpyStream(X, y, target_type="numeric")


def rpool(schema):
    return [reg.KNNRegressor(schema=schema, k=k) for k in (2, 10)] + [
        reg.FIMTDD(schema=schema, grace_period=g) for g in (50, 200)
    ] + [reg.SGDRegressor(schema=schema)]


def reg_per_instance(stream, learner, n):
    stream.restart()
    out = []
    for _ in range(n):
        inst = stream.next_instance()
        out.append(learner.predict(inst))
        learner.train(inst)
    return np.array(out)


@pytest.mark.parametrize("metric", ["rmse", "mae", "r2"])
def test_regression_selectors_fast_path_equals_instance_api(metric):
    st = friedman(drift_at=1500)
    s = st.get_schema()
    makers = [
        lambda j=1: SuccessiveHalvingRegressor(schema=s, base_regressors=rpool(s), budget=6000, metric=metric,
                                               number_of_jobs=j),
        lambda j=1: BanditRegressor(schema=s, base_regressors=rpool(s), metric=metric,
                                    policy=EpsilonGreedy(0.2, 30), random_seed=3),
        lambda j=1: AdaptiveModelSelectionRegressor(schema=s, base_regressors=rpool(s), metric=metric, top_m=2,
                                                    reset_worst=1, window_size=400, number_of_jobs=j),
    ]
    for make in makers:
        expected = reg_per_instance(st, make(), 3000)
        got = fast(st, make(), 3000)[0]
        assert np.array_equal(got, expected), make().__class__.__name__
        assert np.array_equal(fast(st, make(3), 3000)[0], expected)


def test_regression_selector_info_pickle_and_errors():
    st = friedman()
    s = st.get_schema()
    m = AdaptiveModelSelectionRegressor(schema=s, base_regressors=rpool(s))
    st.restart()
    for _ in range(800):
        m.train(st.next_instance())
    m2 = pickle.loads(pickle.dumps(m))
    rest = [st.next_instance() for _ in range(500)]
    for inst in rest:
        assert m.predict(inst) == m2.predict(inst)
        m.train(inst)
        m2.train(inst)
    info = m.get_model_info()
    assert info["metric"] == "rmse" and info["instances_seen"] == 1300 and len(info["model_rmse"]) == 5
    assert isinstance(m.best_model, type(rpool(s)[info["best_model_index"]]))
    sh = SuccessiveHalvingRegressor(schema=s, base_regressors=[reg.KNNRegressor, reg.FIMTDD], budget=1000)
    assert sh.get_model_info()["total_models"] == 2
    b = BanditRegressor(schema=s, base_regressors=rpool(s))
    assert b.policy.arm_counts == [0] * 5
    with pytest.raises(ValueError):
        SuccessiveHalvingRegressor(schema=s, base_regressors=rpool(s), metric="accuracy")
    with pytest.raises(ValueError):
        AdaptiveModelSelectionRegressor(schema=s, base_regressors=[])
    with pytest.raises(TypeError):
        AdaptiveModelSelectionRegressor(schema=s, base_regressors=[HoeffdingTree])
    with pytest.raises(NotImplementedError):
        BanditRegressor(schema=s, base_regressors=rpool(s), policy=object())


def test_r2_ranks_like_rmse_in_successive_halving():
    """All candidates of a rung are scored on the same rows, so R² (shared
    total sum of squares) ranks them exactly like RMSE."""
    st = friedman(drift_at=1000)
    s = st.get_schema()
    a = SuccessiveHalvingRegressor(schema=s, base_regressors=rpool(s), budget=6000, metric="rmse")
    b = SuccessiveHalvingRegressor(schema=s, base_regressors=rpool(s), budget=6000, metric="r2")
    assert np.array_equal(fast(st, a, 3000)[0], fast(st, b, 3000)[0])
    assert a.native.selector_state()["rankings"] == b.native.selector_state()["rankings"]


def test_bandit_regressor_seeded():
    st = friedman()
    s = st.get_schema()
    mk = lambda seed: BanditRegressor(schema=s, base_regressors=rpool(s), random_seed=seed,  # noqa: E731
                                      policy=EpsilonGreedy(0.3, 10))
    a, b, c = fast(st, mk(1), 2000)[0], fast(st, mk(1), 2000)[0], fast(st, mk(2), 2000)[0]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


class _NegRmse:
    """CapyMOA-evaluator shim: `update(y, pred)`, `accuracy()` = -RMSE."""

    def __init__(self, schema=None):
        self.n, self.sse = 0.0, 0.0

    def update(self, y, pred):
        self.sse += (y - pred) * (y - pred)
        self.n += 1.0

    def accuracy(self):
        return 0.0 if self.n == 0 else -((self.sse / self.n) ** 0.5)


class _RegInstance:
    """A regression instance with the `y_index` CapyMOA's selectors read."""

    def __init__(self, inst):
        self.x, self.y_value, self.y_index = inst.x, inst.y_value, inst.y_value


def _capymoa_reference(capymoa, module, monkeypatch):
    mod = importlib.import_module(f"capymoa.automl.{module}")
    monkeypatch.setattr(mod, "ClassificationEvaluator", _NegRmse)
    return mod


def test_successive_halving_regressor_equals_capymoa_algorithm(capymoa, monkeypatch):
    """CapyMOA's own SuccessiveHalvingClassifier code, run over fugaxml
    regressors with -RMSE as its 'accuracy', gives exactly our predictions."""
    mod = _capymoa_reference(capymoa, "_successive_halving_classifier", monkeypatch)
    st = friedman(drift_at=1500)
    s = st.get_schema()
    cschema = capymoa["stream"].stream_from_file(ELEC).get_schema()  # only passed through
    ref = mod.SuccessiveHalvingClassifier(schema=cschema, base_classifiers=[lambda schema, m=m: m for m in rpool(s)],
                                          budget=6000, eta=2.0, min_models=1)
    st.restart()
    expected = []
    for _ in range(3000):
        inst = _RegInstance(st.next_instance())
        expected.append(ref.predict(inst))
        ref.train(inst)
    ours = SuccessiveHalvingRegressor(schema=s, base_regressors=rpool(s), budget=6000)
    got = fast(st, ours, 3000)[0]
    assert np.array_equal(got, np.array(expected))
    info = ours.get_model_info()
    assert info["current_rung"] == ref._n_rungs and info["best_model_index"] == ref._best_model_idx
    assert info["budget_used"] == ref._budget_used


def test_bandit_regressor_without_exploration_equals_capymoa_algorithm(capymoa, monkeypatch):
    """epsilon = 0; CapyMOA's burn-in counts pulls (rounds x arms)."""
    mod = _capymoa_reference(capymoa, "_bandit_classifier", monkeypatch)
    st = friedman()
    s = st.get_schema()
    rounds, models = 20, rpool(s)
    cschema = capymoa["stream"].stream_from_file(ELEC).get_schema()
    ref = mod.BanditClassifier(schema=cschema, base_classifiers=[lambda schema, m=m: m for m in models],
                               policy=mod.EpsilonGreedy(epsilon=0.0, burn_in=rounds * len(models)))
    st.restart()
    expected = []
    for _ in range(2000):
        inst = _RegInstance(st.next_instance())
        expected.append(ref.predict(inst))
        ref.train(inst)
    ours = BanditRegressor(schema=s, base_regressors=rpool(s), policy=EpsilonGreedy(0.0, rounds))
    got = fast(st, ours, 2000)[0]
    assert np.array_equal(got, np.array(expected))
    assert ours.policy.arm_counts == ref.policy.arm_counts
    assert ours.policy.total_pulls == ref.policy.total_pulls
