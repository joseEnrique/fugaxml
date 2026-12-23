"""Calibrators, thresholds, alert rules, anomaly pipelines and incident metrics (`fugaxml.alerts`)."""
import functools
import os
import pickle

import numpy as np
import pytest

from fugaxml import _checkpoint, _core
from fugaxml.alerts import (
    AdaptiveThreshold, Alert, AlertCooldown, AnomalyEnsemble, AnomalyLikelihood, AnomalyPipeline, ConformalScoreCalibrator,
    ConsecutiveAnomalies, DriftAdaptiveDetector, DynamicThreshold, GaussianTailCalibrator, Hysteresis, QuantileThreshold,
    RollingQuantileCalibrator, SPOTProbabilityCalibrator, StaticThreshold, incident_metrics,
)
from fugaxml.core import Instance
from fugaxml.anomaly import HalfSpaceTrees, Loda, OnlineIsolationForest, RobustRandomCutForest
from fugaxml.evaluation import prequential_evaluation_anomaly
from fugaxml.preprocessing import StandardScaler
from fugaxml.stream import NumpyStream

REFERENCE = os.path.join(os.path.dirname(__file__), "data", "alerts_reference.npz")


def stream(n=3000, seed=0, burst=None):
    """Uniform rows with a burst of rows elsewhere, labelled 1 (two thirds in, 20 rows, unless given)."""
    rng = np.random.default_rng(seed)
    start, end = burst or (2 * n // 3, 2 * n // 3 + 20)
    X, y = rng.uniform(0.3, 0.7, size=(n, 4)), np.zeros(n, dtype=int)
    X[start:end] = rng.uniform(0.9, 1.0, size=(end - start, 4))
    y[start:end] = 1
    return NumpyStream(X, y), X, y


def test_calibrators_and_the_dynamic_threshold_match_the_reference():
    """Against outputs recorded from an independent implementation (section 1 of the report)."""
    ref = np.load(REFERENCE)
    xs = ref["scores"]
    # the reference divides the rank by n; the conformal p-value divides by n + 1
    n = np.minimum(np.arange(len(xs)), 300)
    ours = ConformalScoreCalibrator(300).update_many(xs)
    assert np.allclose(ours * (n + 1) / np.maximum(n, 1), ref["conformal_300"], atol=1e-12)
    for name, calibrator, tolerance in [
        ("gaussian_tail_500_1", GaussianTailCalibrator(500, 1), 1e-12),
        ("gaussian_tail_all_10", GaussianTailCalibrator(None, 10), 1e-12),
        ("likelihood_50_20_500_10_5", AnomalyLikelihood(50, 20, 500, 10, 5), 1e-12),
        ("likelihood_default", AnomalyLikelihood(), 1e-12),
        ("spot_1e3_500_95_0_200", SPOTProbabilityCalibrator(1e-3, 500, 0.95, 0, 200), 1e-8),
        ("spot_1e3_500_95_10_200", SPOTProbabilityCalibrator(1e-3, 500, 0.95, 10, 200), 1e-8),
    ]:
        assert np.allclose(calibrator.update_many(xs), ref[name], atol=tolerance, rtol=0), name
    for name, threshold in [("dynamic_300_10", DynamicThreshold(300, 10.0)), ("dynamic_500_30", DynamicThreshold(500, 30.0))]:
        ours = threshold.update_many(xs) > 0
        assert ref[name].sum() > 20 and np.array_equal(ours, ref[name]), name


def test_the_tail_fit_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    for shape in (0.3, 0.0, -0.2):
        y = stats.genpareto.rvs(shape, scale=2.0, size=400, random_state=rng)
        gamma, sigma = _core.gpd_fit(y)
        expected, _, scale = stats.genpareto.fit(y, floc=0)
        assert abs(gamma - expected) < 2e-3 and abs(sigma / scale - 1) < 2e-3, (shape, gamma, expected)
    with pytest.raises(ValueError, match="positive"):
        _core.gpd_fit(np.array([1.0, 0.0]))


@pytest.mark.parametrize("detector", [HalfSpaceTrees, RobustRandomCutForest, Loda, OnlineIsolationForest])
def test_a_conformal_calibrator_gives_any_detector_the_same_alert_rate(detector):
    """The scores of these detectors are on different scales; after the calibrator, 0.99 means the same for all."""
    data, X, _ = stream(6000, burst=(0, 1))
    model = detector(data.get_schema()) | ConformalScoreCalibrator(500) | StaticThreshold(0.99)
    scores, values, alerts = model.update_many(X)
    rate = alerts[1000:].mean()
    assert 0.002 < rate < 0.03, rate  # 0.01 for exchangeable scores; those of a detector that keeps learning are not quite
    assert values.min() >= 0 and values.max() < 1


def test_a_pipeline_is_its_steps_in_order():
    data, X, y = stream()
    schema = data.get_schema()
    model = StandardScaler(schema) | RobustRandomCutForest(schema) | ConformalScoreCalibrator(500) | QuantileThreshold(0.99) | AlertCooldown(10)
    assert isinstance(model, AnomalyPipeline) and len(model.steps) == 5
    assert str(model) == "StandardScaler | RobustRandomCutForest | ConformalScoreCalibrator | QuantileThreshold | AlertCooldown"
    scaler, forest = StandardScaler(schema), RobustRandomCutForest(schema)
    calibrator, threshold, cooldown = ConformalScoreCalibrator(500), QuantileThreshold(0.99), AlertCooldown(10)
    results = []
    for i, instance in enumerate(data):
        if i == 2000:
            before = model.score_instance(instance), model.predict(instance)
            assert (model.score_instance(instance), model.predict(instance)) == before, "asking changes nothing"
        result = model.update(instance)
        score = forest.score_then_train(Instance(schema, scaler.update(instance.x)))
        value = calibrator.update(score)
        assert result == Alert(score, value, bool(cooldown.update(threshold.update(value))))
        results.append(result)
    alerts = np.array([r.alert for r in results])
    assert alerts[2000:2020].any() and alerts.sum() < 60
    assert incident_metrics(alerts, y)["detected"] == 1


def test_update_many_is_update_row_by_row():
    data, X, _ = stream(1500)
    schema = data.get_schema()
    for build in (
        lambda: HalfSpaceTrees(schema) | RollingQuantileCalibrator(200) | Hysteresis(0.99, 0.9),
        lambda: StandardScaler(schema) | Loda(schema) | GaussianTailCalibrator(300) | StaticThreshold(0.999) | ConsecutiveAnomalies(2),
        lambda: RobustRandomCutForest(schema) | AdaptiveThreshold(3.0, 500),
        lambda: OnlineIsolationForest(schema) | ConformalScoreCalibrator(200),
    ):
        one, many = build(), build()
        rows = [one.update(instance) for instance in data]
        data.restart()
        scores, values, alerts = many.update_many(X)
        assert np.array_equal(scores, [r.score for r in rows]) and np.array_equal(values, [r.value for r in rows])
        assert (alerts is None and rows[0].alert is None) or np.array_equal(alerts, [r.alert for r in rows])


def test_a_pipeline_of_stages_takes_scores():
    model = ConformalScoreCalibrator(100) | StaticThreshold(0.98)
    xs = np.random.default_rng(0).normal(size=500)
    results = [model.update(x) for x in xs]
    assert results[-1].score == xs[-1] and 0 <= results[-1].value < 1 and results[-1].alert in (True, False)
    assert model.update(50.0).alert is True


def test_what_is_not_a_pipeline_is_refused():
    schema = stream(100)[0].get_schema()
    with pytest.raises(ValueError, match="transforms, then one detector"):
        ConformalScoreCalibrator() | HalfSpaceTrees(schema)
    with pytest.raises(ValueError, match="transforms, then one detector"):
        HalfSpaceTrees(schema) | HalfSpaceTrees(schema)
    with pytest.raises(ValueError, match="need a detector"):
        StandardScaler(schema) | ConformalScoreCalibrator()
    with pytest.raises(TypeError, match="int is not"):
        HalfSpaceTrees(schema) | 3


@pytest.mark.parametrize("build", [
    lambda: ConformalScoreCalibrator(0),
    lambda: ConformalScoreCalibrator(10.5),
    lambda: GaussianTailCalibrator(0),
    lambda: AnomalyLikelihood(window_size=50),
    lambda: SPOTProbabilityCalibrator(q=0.05),
    lambda: SPOTProbabilityCalibrator(level=1.0),
    lambda: QuantileThreshold(1.0),
    lambda: AdaptiveThreshold(-1.0),
    lambda: DynamicThreshold(p=1.0),
    lambda: Hysteresis(0.5, 0.9),
    lambda: ConsecutiveAnomalies(0),
    lambda: AlertCooldown(-1),
    lambda: StaticThreshold(float("nan")),
])
def test_invalid_parameters_are_refused(build):
    with pytest.raises(ValueError):
        build()


def test_thresholds_say_where_they_are():
    assert StaticThreshold(0.9).threshold == 0.9
    quantile = QuantileThreshold(0.9, 100)
    assert quantile.threshold == float("inf")
    quantile.update_many(np.arange(9.0))
    assert quantile.threshold == 8.0 and quantile.update(8.0) == 0.0 and quantile.update(9.5) == 1.0
    spot = SPOTProbabilityCalibrator(q=1e-3, num_init=200)
    assert spot.threshold == float("inf")
    xs = np.random.default_rng(0).exponential(size=200)
    spot.update_many(xs)
    assert xs.max() * 0.5 < spot.threshold < 30
    assert Hysteresis(0.9, 0.5).threshold is None


def test_scores_that_are_not_numbers_do_not_enter_the_state():
    for stage in (ConformalScoreCalibrator(50), GaussianTailCalibrator(), AnomalyLikelihood(5, 5, 50, 5, 2), SPOTProbabilityCalibrator(num_init=50),
                  QuantileThreshold(0.9, 50), AdaptiveThreshold(), DynamicThreshold(50, 5.0)):
        clean, dirty = pickle.loads(pickle.dumps(stage)), stage
        xs = np.random.default_rng(0).uniform(size=300)
        for i, x in enumerate(xs):
            if i % 50 == 10:
                assert dirty.update(float("nan")) == 0.0
                dirty.update(float("inf"))
            assert dirty.update(x) == clean.update(x), str(stage)


def models(schema):
    return {
        "pipeline": lambda: StandardScaler(schema) | RobustRandomCutForest(schema) | SPOTProbabilityCalibrator(num_init=300) | StaticThreshold(0.999) | AlertCooldown(5),
        "likelihood": lambda: HalfSpaceTrees(schema) | AnomalyLikelihood(100, 50, 1000, 20, 5) | Hysteresis(0.999, 0.9),
        "dynamic": lambda: Loda(schema) | DynamicThreshold(300, 10.0),
        "ensemble": lambda: AnomalyEnsemble([HalfSpaceTrees(schema) | ConformalScoreCalibrator(300), RobustRandomCutForest(schema) | RollingQuantileCalibrator(300)], "max")
        | GaussianTailCalibrator(500, 3) | AdaptiveThreshold(2.0, 300) | ConsecutiveAnomalies(2),
        "adaptive": lambda: DriftAdaptiveDetector(schema, functools.partial(HalfSpaceTrees, window_size=100), warm_up=200) | ConformalScoreCalibrator(300) | QuantileThreshold(0.99, 300),
    }


@pytest.mark.parametrize("name", ["pipeline", "likelihood", "dynamic", "ensemble", "adaptive"])
def test_a_saved_model_continues_the_same(name, tmp_path):
    data, X, _ = stream(2400, burst=(1500, 1600))
    build = models(data.get_schema())[name]
    whole, stopped = build(), build()
    instances = list(data)
    expected = [whole.update(instance) for instance in instances]
    got = [stopped.update(instance) for instance in instances[:1203]]
    saved = _checkpoint.save_learner(stopped, str(tmp_path / "model"))
    restored = _checkpoint.load_learner(saved, str(tmp_path / "model"))
    got += [restored.update(instance) for instance in instances[1203:]]
    assert got == expected
    assert any(r.alert for r in expected) or name == "dynamic"


def test_an_ensemble_combines_its_members():
    data, X, _ = stream(800)
    schema = data.get_schema()
    members = lambda: [HalfSpaceTrees(schema) | ConformalScoreCalibrator(200), RobustRandomCutForest(schema) | ConformalScoreCalibrator(200), Loda(schema) | ConformalScoreCalibrator(200)]  # noqa: E731
    alone = members()
    ensembles = {how: AnomalyEnsemble(members(), how) for how in ("mean", "max", "median")}
    for instance in data:
        values = [m.score_then_train(instance) for m in alone]
        looked = ensembles["mean"].score_instance(instance)
        for how, combine in (("mean", np.mean), ("max", np.max), ("median", np.median)):
            assert ensembles[how].score_then_train(instance) == pytest.approx(combine(values), abs=1e-15)
        assert looked == pytest.approx(np.mean(values), abs=1e-15)
    with pytest.raises(ValueError, match="combine"):
        AnomalyEnsemble(members(), "sum")
    with pytest.raises(ValueError, match="at least one detector"):
        AnomalyEnsemble([ConformalScoreCalibrator()])


def test_a_detector_is_replaced_after_its_scores_change():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.uniform(0.2, 0.4, size=(3000, 3)), rng.uniform(0.6, 0.8, size=(3000, 3))])
    data = NumpyStream(X, np.arange(len(X)) == len(X) - 1)  # a stream needs two classes; the label is not used
    schema = data.get_schema()
    build = functools.partial(HalfSpaceTrees, window_size=250)
    adaptive, plain = DriftAdaptiveDetector(schema, build, warm_up=500), build(schema)
    first = adaptive.detector
    for i, instance in enumerate(data):
        score = adaptive.score_then_train(instance)
        assert i >= 3000 or (score == plain.score_then_train(instance) and adaptive.drifts == 0), "the same detector until the change"
    assert adaptive.drifts >= 1 and adaptive.detector is not first
    with pytest.raises(ValueError, match="warm_up"):
        DriftAdaptiveDetector(schema, build, warm_up=0)


def test_incident_metrics():
    labels = [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0]
    alerts = [1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    m = incident_metrics(alerts, labels)
    assert (m["incidents"], m["detected"], m["incident_recall"], m["delays"], m["mean_delay"]) == (2, 1, 0.5, [1], 1.0)
    assert (m["alert_instances"], m["alert_episodes"], m["false_alarm_episodes"], m["false_alarm_instances"]) == (5, 3, 2, 3)
    assert m["episode_precision"] == pytest.approx(1 / 3) and m["false_alarms_per_1000"] == pytest.approx(2000 / 12)
    early = incident_metrics(alerts, labels, early=1)
    assert (early["detected"], early["delays"], early["false_alarm_episodes"], early["median_delay"]) == (2, [1, -1], 1, 0.0)
    nothing = incident_metrics([0, 0, 0], [0, 0, 0])
    assert nothing["incident_recall"] is None and nothing["episode_precision"] is None and nothing["mean_delay"] is None
    with pytest.raises(ValueError, match="same length"):
        incident_metrics([0, 1], [0, 1, 0])


def test_a_pipeline_is_evaluated_as_a_detector():
    data, X, y = stream()
    schema = data.get_schema()
    results = prequential_evaluation_anomaly(data, RobustRandomCutForest(schema) | ConformalScoreCalibrator(500), store_predictions=True)
    data.restart()
    raw = prequential_evaluation_anomaly(data, RobustRandomCutForest(schema), store_predictions=True)
    assert results.auc() > 0.95 and raw.auc() > 0.95
    assert 0 <= results.predictions().min() and results.predictions().max() < 1 and raw.predictions().max() > 1
