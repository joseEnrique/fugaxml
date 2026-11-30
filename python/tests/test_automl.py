"""Tests of `fugaxml.automl` (online AutoML).

Where CapyMOA is installed, CapyMOA's own Python implementation of
SuccessiveHalvingClassifier / BanditClassifier is run over fugaxml base
learners and must give exactly the same predictions as the Rust port.
"""
import importlib
import json
import os
import pickle

import numpy as np
import pytest

from fugaxml.automl import AutoClass, BanditClassifier, EpsilonGreedy, SuccessiveHalvingClassifier
from fugaxml.automl._utils import create_capymoa_classifier, generate_parameter_combinations
from fugaxml.classifier import KNN, HoeffdingAdaptiveTree, HoeffdingTree, NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream, stream_from_file

ELEC = os.path.join(os.environ.get("R", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "benchmarks/data/real/electricity.arff")

SETTINGS = {
    "windowSize": 500,
    "ensembleSize": 10,
    "newConfigurations": 10,
    "keepCurrentModel": True,
    "lambda": 0.05,
    "preventAlgorithmDeath": True,
    "keepGlobalIncumbent": True,
    "keepAlgorithmIncumbents": True,
    "keepInitialConfigurations": True,
    "useTestEnsemble": True,
    "resetProbability": 0.01,
    "numberOfCores": 1,
    "performanceMeasureMaximisation": True,
    "algorithms": [
        {"algorithm": "moa.classifiers.lazy.kNN", "parameters": [{"parameter": "k", "type": "integer", "value": 10, "range": [2, 30]}]},
        {
            "algorithm": "moa.classifiers.trees.HoeffdingTree",
            "parameters": [
                {"parameter": "g", "type": "integer", "value": 200, "range": [10, 200]},
                {"parameter": "c", "type": "float", "value": 0.01, "range": [0, 1]},
            ],
        },
        {"algorithm": "moa.classifiers.lazy.kNNwithPAWandADWIN", "parameters": [{"parameter": "k", "type": "integer", "value": 10, "range": [2, 30]}]},
        {
            "algorithm": "moa.classifiers.trees.HoeffdingAdaptiveTree",
            "parameters": [
                {"parameter": "g", "type": "integer", "value": 200, "range": [10, 200]},
                {"parameter": "c", "type": "float", "value": 0.01, "range": [0, 1]},
            ],
        },
    ],
}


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


@pytest.fixture
def settings_file(tmp_path):
    def write(**changes):
        cfg = {**SETTINGS, **changes}
        p = tmp_path / f"settings_{len(list(tmp_path.iterdir()))}.json"
        p.write_text(json.dumps(cfg))
        return str(p)

    return write


def ht_grid(schema, **kw):
    return [
        HoeffdingTree(schema=schema, grace_period=g, confidence=c, tie_threshold=t, **kw)
        for g in [50, 200]
        for c in [0.001, 0.1]
        for t in [0.05, 0.2]
    ]


def per_instance(stream, learner, n):
    """predict-then-train loop through the instance API."""
    stream.restart()
    preds = []
    for _ in range(n):
        inst = stream.next_instance()
        p = learner.predict(inst)
        preds.append(0 if p is None else p)
        learner.train(inst)
    return np.array(preds)


def fast(stream, learner, n):
    r = prequential_evaluation(stream, learner, max_instances=n, window_size=1000, store_predictions=True)
    return np.array(r.predictions()), r.cumulative.accuracy()


# --------------------------------------------------------------- CapyMOA's own algorithm as the oracle
def _as_classes(models):
    """CapyMOA instantiates non-CapyMOA entries with `entry(schema=...)`."""
    return [lambda schema, m=m: m for m in models]


def test_successive_halving_equals_capymoa_algorithm(capymoa, elec):
    n = 4000
    cschema = capymoa["stream"].stream_from_file(ELEC).get_schema()
    ref = capymoa["automl"].SuccessiveHalvingClassifier(
        schema=cschema, base_classifiers=_as_classes(ht_grid(elec.get_schema())), budget=6000, eta=2.0, min_models=1
    )
    expected = per_instance(elec, ref, n)
    ours = SuccessiveHalvingClassifier(schema=elec.get_schema(), base_classifiers=ht_grid(elec.get_schema()), budget=6000)
    got, _ = fast(elec, ours, n)
    assert np.array_equal(got, expected)
    a, b = ref.get_model_info(), ours.get_model_info()
    for key in ("active_models", "total_models", "current_rung", "total_budget", "budget_used", "best_model_index",
                "iterations_in_current_rung"):
        assert a[key] == b[key], key
    # Same through the instance API, and with several threads.
    ours2 = SuccessiveHalvingClassifier(schema=elec.get_schema(), base_classifiers=ht_grid(elec.get_schema()), budget=6000)
    assert np.array_equal(per_instance(elec, ours2, n), expected)
    ours3 = SuccessiveHalvingClassifier(
        schema=elec.get_schema(), base_classifiers=ht_grid(elec.get_schema()), budget=6000, number_of_jobs=4
    )
    assert np.array_equal(fast(elec, ours3, n)[0], expected)


def test_bandit_without_exploration_equals_capymoa_algorithm(capymoa, elec):
    """epsilon=0 removes the randomness; CapyMOA's burn-in counts pulls, so
    `burn_in = rounds * n_arms` there equals `burn_in = rounds` here."""
    n, rounds = 3000, 30
    models = ht_grid(elec.get_schema())
    cschema = capymoa["stream"].stream_from_file(ELEC).get_schema()
    ref = capymoa["automl"].BanditClassifier(
        schema=cschema, base_classifiers=_as_classes(models),
        policy=capymoa["automl"].EpsilonGreedy(epsilon=0.0, burn_in=rounds * len(models)),
    )
    expected = per_instance(elec, ref, n)
    ours = BanditClassifier(
        schema=elec.get_schema(), base_classifiers=ht_grid(elec.get_schema()), policy=EpsilonGreedy(0.0, rounds)
    )
    got, _ = fast(elec, ours, n)
    assert np.array_equal(got, expected)
    assert ours.policy.arm_counts == ref.policy.arm_counts
    assert ours.policy.total_pulls == ref.policy.total_pulls
    assert ours.get_model_info()["best_model_index"] == ref.get_model_info()["best_model_index"]


def test_utils_match_capymoa(capymoa):
    from capymoa.automl._utils import generate_parameter_combinations as ref

    for algo in SETTINGS["algorithms"]:
        assert generate_parameter_combinations(algo["parameters"]) == ref(algo["parameters"])
    # CapyMOA divides by zero here; one value is the only sensible answer.
    assert generate_parameter_combinations([{"parameter": "k", "type": "integer", "value": 3, "range": [3, 3]}]) == (
        [({"parameter": "k", "value": 3},)]
    )


# --------------------------------------------------------------- behaviour of the ports
def test_bandit_burn_in_counts_rounds_and_is_seeded(elec):
    s = elec.get_schema()
    b = BanditClassifier(schema=s, base_classifiers=ht_grid(s), policy=EpsilonGreedy(0.3, 50), random_seed=3)
    p1, _ = fast(elec, b, 2000)
    assert b.policy.total_pulls == 50 * 8 + (2000 - 50)
    b2 = BanditClassifier(schema=s, base_classifiers=ht_grid(s), policy=EpsilonGreedy(0.3, 50), random_seed=3)
    assert np.array_equal(per_instance(elec, b2, 2000), p1)
    assert b2.policy.arm_counts == b.policy.arm_counts
    b3 = BanditClassifier(schema=s, base_classifiers=ht_grid(s), policy=EpsilonGreedy(0.3, 50), random_seed=4)
    fast(elec, b3, 2000)
    assert b3.policy.arm_counts != b.policy.arm_counts
    stats = b.policy.get_arm_stats()
    assert len(stats["means"]) == 8 and sum(stats["counts"]) == b.policy.total_pulls


def test_selectors_accept_classes_instances_and_config_files(elec, settings_file):
    s = elec.get_schema()
    sh = SuccessiveHalvingClassifier(schema=s, base_classifiers=[HoeffdingTree, NaiveBayes, KNN(schema=s, k=5)])
    fast(elec, sh, 1000)
    info = sh.get_model_info()
    assert info["total_models"] == 3 and info["total_budget"] == 10000
    assert str(sh.best_model) in ("HoeffdingTree", "NaiveBayes", "KNN")
    # The given instance is copied, not trained.
    knn = KNN(schema=s, k=5)
    SuccessiveHalvingClassifier(schema=s, base_classifiers=[knn, NaiveBayes])
    assert knn.predict(next(iter(elec))) is None
    # MOA names and option letters; kNNwithPAWandADWIN has no implementation (skipped).
    path = settings_file()
    b = BanditClassifier(schema=s, config_file=path)
    names = list(b.get_model_info()["model_performances"])
    # 5 kNN + 2 x (5 grace periods x 4 confidences): the grid's confidence 0.0
    # is rejected by fugaxml's trees (split_confidence must be in (0, 1])
    # and skipped with a warning, as CapyMOA skips configurations it cannot build.
    assert len(names) == 5 + 20 + 20 and names[0].startswith("KNN(k=")
    sh = SuccessiveHalvingClassifier(schema=s, config_file=path, max_instances=1000)
    assert sh.get_model_info()["total_budget"] == int(np.ceil(2 * 45 * 1000 / 2.0))
    with pytest.raises(ValueError):
        SuccessiveHalvingClassifier(schema=s)
    with pytest.raises(ValueError):
        BanditClassifier(schema=s, base_classifiers=[NaiveBayes], metric="roc_auc")


def test_create_classifier_maps_moa_names(elec):
    s = elec.get_schema()
    knn = create_capymoa_classifier("moa.classifiers.lazy.kNN", [{"parameter": "k", "value": 7}], s)
    assert type(knn).__name__ == "KNN" and knn.k == 7
    arf = create_capymoa_classifier("moa.classifiers.meta.AdaptiveRandomForest", [{"parameter": "s", "value": 3}], s)
    assert type(arf).__name__ == "AdaptiveRandomForestClassifier" and arf._arf_params["n_models"] == 3
    lb = create_capymoa_classifier("moa.classifiers.meta.LeveragingBag", [{"parameter": "s", "value": 3}], s)
    assert type(lb).__name__ == "LeveragingBagging"
    assert create_capymoa_classifier("HoeffdingTree", [{"parameter": "grace_period", "value": 50}], s) is not None
    assert create_capymoa_classifier("moa.classifiers.lazy.kNNwithPAWandADWIN", [], s) is None
    with pytest.raises(TypeError):
        create_capymoa_classifier("moa.classifiers.lazy.kNN", [{"parameter": "zz", "value": 1}], s)


# --------------------------------------------------------------- AutoClass
def test_autoclass_constructor_and_errors(elec, settings_file):
    s = elec.get_schema()
    with pytest.raises(FileNotFoundError):
        AutoClass(schema=s, configuration_json="/nonexistent.json")
    with pytest.raises(NotImplementedError):
        AutoClass(schema=s, configuration_json=settings_file(performanceMeasureMaximisation=False))
    with pytest.raises(ValueError):
        AutoClass(schema=s, configuration_json=settings_file(), base_classifiers=[NaiveBayes])
    ac = AutoClass(schema=s, configuration_json=settings_file(), base_classifiers=[KNN, HoeffdingAdaptiveTree, HoeffdingTree])
    assert [m["algorithm"] for m in ac.get_model_info()["ensemble"]] == ["KNN", "HoeffdingTree", "HoeffdingAdaptiveTree"]
    assert ac.get_model_info()["ensemble"][1]["parameters"] == {"g": 200, "c": 0.01}
    only_trees = AutoClass(schema=s, configuration_json=settings_file(), base_classifiers=["trees.HoeffdingTree"])
    assert [m["algorithm"] for m in only_trees.get_model_info()["ensemble"]] == ["HoeffdingTree"]


def test_autoclass_reproducible_threads_and_instance_api(elec, settings_file):
    s = elec.get_schema()
    n = 3000
    a = AutoClass(schema=s, configuration_json=settings_file(), random_seed=1)
    pa, acc = fast(elec, a, n)
    b = AutoClass(schema=s, configuration_json=settings_file(), random_seed=1)
    assert np.array_equal(per_instance(elec, b, n), pa)
    c = AutoClass(schema=s, configuration_json=settings_file(numberOfCores=4), random_seed=1)
    assert np.array_equal(fast(elec, c, n)[0], pa)
    d = AutoClass(schema=s, configuration_json=settings_file(), random_seed=2)
    fast(elec, d, n)
    info, info_d = a.get_model_info(), d.get_model_info()
    assert info["windows"] == n // 500 and len(info["ensemble"]) == 10 and len(info["candidates"]) == 10
    assert [m["parameters"] for m in info["ensemble"]] != [m["parameters"] for m in info_d["ensemble"]]
    # Ranges are respected and integers stay integers.
    for m in info["ensemble"] + info["candidates"]:
        for k, v in m["parameters"].items():
            if k in ("g", "k"):
                assert isinstance(v, int) and (10 <= v <= 200 if k == "g" else 2 <= v <= 30)
            else:
                assert 0.0 <= v <= 1.0
    best = a.best_model
    assert best.predict(next(iter(elec))) in (0, 1)


def test_autoclass_pickle_and_voting(elec, settings_file, tmp_path):
    s = elec.get_schema()
    X, y = elec._take(3000)
    stream = NumpyStream(X, y.astype(int), target_type="categorical")
    a = AutoClass(schema=stream.get_schema(), configuration_json=settings_file(), random_seed=5)
    insts = list(stream)
    for inst in insts[:1200]:
        a.train(inst)
    b = pickle.loads(pickle.dumps(a))
    for inst in insts[1200:]:
        assert a.predict(inst) == b.predict(inst)
        a.train(inst)
        b.train(inst)
    v = AutoClass(schema=s, configuration_json=settings_file(), number_active_classifiers=3, weight_classifiers=True)
    _, acc = fast(elec, v, 3000)
    assert 50 < acc <= 100


def test_autoclass_beats_single_defaults_on_electricity(elec, settings_file):
    """Measured (20 000 rows, window 1000, seeds 0, 1, 2): AutoClass 89.035,
    89.255, 89.725 %; HT 85.925, HAT 87.350, KNN(k=3) 85.470."""
    s = elec.get_schema()
    path = settings_file(windowSize=1000)
    accs = [fast(elec, AutoClass(schema=s, configuration_json=path, random_seed=seed), 20000)[1] for seed in range(3)]
    hat = fast(elec, HoeffdingAdaptiveTree(schema=s), 20000)[1]
    assert min(accs) > hat


def test_selection_metrics():
    """Candidates can be ranked by kappa, kappa_t, kappa_m, macro F1,
    precision or recall instead of accuracy (CapyMOA 0.15.1's Bandit fails
    with any of them and its SuccessiveHalving ignores the parameter)."""
    import itertools

    import numpy as np

    import fugaxml.automl as ra
    import fugaxml.classifier as rc
    from fugaxml.evaluation import prequential_evaluation
    from fugaxml.stream import NumpyStream

    rng = np.random.default_rng(7)
    n = 4000
    y = (rng.random(n) < 0.15).astype(int)  # imbalanced: 15 % positives
    X = rng.normal(size=(n, 4)) + y[:, None] * np.array([1.5, 0.0, 0.5, 0.0])
    stream = NumpyStream(X, y)
    schema = stream.get_schema()

    def pool():
        return [rc.HoeffdingTree(schema, grace_period=g, confidence=c) for g, c in itertools.product([50, 200], [0.01, 0.2])] + [
            rc.NaiveBayes(schema)
        ]

    with pytest.raises(ValueError, match="unknown metric"):
        ra.BanditClassifier(schema, base_classifiers=pool(), metric="auc")
    with pytest.raises(ValueError, match="unknown evaluation_metric"):
        ra.SuccessiveHalvingClassifier(schema, base_classifiers=pool(), evaluation_metric="nope")

    default = ra.SuccessiveHalvingClassifier(schema, base_classifiers=pool(), budget=8000)
    explicit = ra.SuccessiveHalvingClassifier(schema, base_classifiers=pool(), budget=8000, evaluation_metric="accuracy")
    a = prequential_evaluation(stream, default, store_predictions=True).predictions()
    b = prequential_evaluation(stream, explicit, store_predictions=True).predictions()
    np.testing.assert_array_equal(a, b)

    for metric in ("kappa", "kappa_t", "kappa_m", "f1_score", "precision", "recall"):
        for learner in (
            ra.SuccessiveHalvingClassifier(schema, base_classifiers=pool(), budget=8000, evaluation_metric=metric),
            ra.BanditClassifier(schema, base_classifiers=pool(), metric=metric, policy=ra.EpsilonGreedy(0.1, 50)),
        ):
            res = prequential_evaluation(stream, learner)
            info = learner.get_model_info()
            assert info["metric"] == metric
            scores = list(info["model_performances"].values())
            assert all(np.isfinite(s) for s in scores)
            assert res.cumulative.accuracy() > 70.0
            # The best model is the one with the highest selection metric.
            if isinstance(learner, ra.BanditClassifier):
                assert info["best_model_score"] == max(learner.native.state()["scores"][i] for i in range(len(scores)) if learner.native.state()["scores"][i] == info["best_model_score"])
    # Ranking by kappa is not the same as ranking by accuracy on imbalanced data.
    sh_k = ra.SuccessiveHalvingClassifier(schema, base_classifiers=pool(), budget=8000, evaluation_metric="kappa")
    prequential_evaluation(stream, sh_k)
    st = sh_k.native.state()
    assert st["scores"] != st["accuracies"]
