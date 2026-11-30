"""Synthetic generators (`fugaxml.stream.generator`) and drift streams
(`fugaxml.stream.drift`), checked against their definitions and CapyMOA."""
import importlib
import inspect

import numpy as np
import pytest

import fugaxml.stream.drift as D
import fugaxml.stream.generator as G
from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.evaluation import prequential_evaluation

DRIFT_CLASSES = ["DriftStream", "AbruptDrift", "GradualDrift", "Concept", "RecurrentConceptDriftStream"]


@pytest.fixture(scope="module")
def capymoa():
    """The real CapyMOA modules, or skip."""
    try:
        return {name: importlib.import_module(f"capymoa.stream.{name}") for name in ("generator", "drift")}
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


def params(cls):
    return [(p.name, p.default, p.kind) for p in inspect.signature(cls).parameters.values()]


# ------------------------------------------------------------------ API
def test_signatures_match_capymoa(capymoa):
    for name in G.__all__:
        assert params(getattr(G, name)) == params(getattr(capymoa["generator"], name)), name
    for name in DRIFT_CLASSES:
        assert params(getattr(D, name)) == params(getattr(capymoa["drift"], name)), name


def test_schemas_match_capymoa(capymoa):
    for name in G.__all__:
        ours, theirs = getattr(G, name)().get_schema(), getattr(capymoa["generator"], name)().get_schema()
        h = theirs._moa_header
        names = [str(h.attribute(i).name()) for i in range(h.numAttributes())]
        assert ours.feature_names == names[:-1], name
        assert ours.get_nominal_attributes() == theirs.get_nominal_attributes(), name
        assert ours.is_regression() == theirs.is_regression(), name
        if ours.is_classification():
            assert ours.get_label_values() == list(theirs.get_label_values()), name


@pytest.mark.parametrize("name", G.__all__)
def test_next_instance_take_and_restart_agree(name):
    s = getattr(G, name)()
    assert s.has_more_instances()
    first = [s.next_instance() for _ in range(700)]
    X, y = s._take(300)
    s.restart()
    X2, y2 = s._take(1000)
    assert np.array_equal(np.array([i.x for i in first]), X2[:700])
    assert np.array_equal(X, X2[700:]) and np.array_equal(y, y2[700:])
    if s.get_schema().is_classification():
        assert y2.dtype == np.uint32 and [i.y_index for i in first] == y2[:700].tolist()
        assert set(np.unique(y2)) <= set(range(s.get_schema().get_num_classes()))
    with pytest.raises(ValueError, match="infinite"):
        s._take(None)


def test_seeds_change_the_stream_and_str_shows_non_defaults():
    a, b = G.SEA(instance_random_seed=1)._take(50)[0], G.SEA(instance_random_seed=2)._take(50)[0]
    assert not np.array_equal(a, b)
    assert str(G.SEA(function=3)) == "SEA(function=3)"
    assert np.array_equal(G.SEA(instance_random_seed=-1)._take(5)[0], G.SEA(instance_random_seed=-1)._take(5)[0])


def test_invalid_options_raise():
    with pytest.raises(NotImplementedError):
        G.HyperPlaneClassification(number_of_classes=3)
    with pytest.raises(ValueError):
        G.SEA(function=5)
    with pytest.raises(ValueError):
        G.AgrawalGenerator(classification_function=11)
    with pytest.raises(ValueError):
        G.LEDGeneratorDrift(reduce_data=True)
    with pytest.raises(ValueError):
        G.HyperPlaneClassification(number_of_attributes=2, number_of_drifting_attributes=3)


# ------------------------------------------------------------------ definitions
def test_sea_rule_noise_and_balance():
    X, y = G.SEA(function=2, noise_percentage=0)._take(5000)
    assert np.array_equal(y, (X[:, 0] + X[:, 1] > 9).astype(np.uint32))
    X, y = G.SEA(function=1)._take(50000)
    # 10% label noise; sd of the observed rate over 5e4 rows is 0.0013.
    assert abs(((X[:, 0] + X[:, 1] > 8) != y).mean() - 0.10) < 0.006
    _, y = G.SEA(balance_classes=True, noise_percentage=0)._take(1000)
    assert y.mean() == 0.5


def test_stagger_sine_mixed_rules():
    X, y = G.STAGGERGenerator(classification_function=2)._take(3000)
    assert np.array_equal(y == 1, (X[:, 1] == 2) | (X[:, 2] == 0))
    X, y = G.SineGenerator(classification_function=1)._take(3000)
    assert np.array_equal(y == 0, X[:, 1] < np.sin(X[:, 0]))
    X, y = G.SineGenerator(classification_function=4, suppress_irrelevant_attributes=True)._take(3000)
    assert X.shape[1] == 2 and np.array_equal(y == 1, X[:, 1] < 0.5 + 0.3 * np.sin(3 * np.pi * X[:, 0]))
    X, y = G.MixedGenerator()._take(3000)
    two = (X[:, 0] + X[:, 1] + (X[:, 3] < 0.5 + 0.3 * np.sin(3 * np.pi * X[:, 2]))) >= 2
    assert np.array_equal(y == 0, two)


def test_agrawal_ranges_and_function_1():
    X, y = G.AgrawalGenerator(peturbation=0.0)._take(5000)
    assert np.array_equal(y == 0, (X[:, 2] < 40) | (X[:, 2] >= 60))
    assert X[:, 0].min() >= 20000 and X[:, 0].max() <= 150000
    assert np.all(X[X[:, 0] >= 75000, 1] == 0)
    k = 9 - X[:, 5]
    assert np.all((X[:, 6] >= 0.5 * k * 1e5) & (X[:, 6] <= 1.5 * k * 1e5))
    Xp, _ = G.AgrawalGenerator(peturbation=0.2)._take(5000)
    assert Xp[:, 6].max() > 1e6  # house values are perturbed within their own range


def test_led_digits_and_drift_positions():
    X, y = G.LEDGenerator(noise_percentage=0, reduce_data=True)._take(500)
    eight = X[y == 8]
    assert eight.shape[1] == 7 and np.all(eight == 1)
    Xd, yd = G.LEDGeneratorDrift(noise_percentage=0, number_of_attributes_with_drift=7)._take(500)
    assert np.all(Xd[yd == 8][:, 7:14] == 1)


def test_waveform_class_means():
    X, y = G.WaveformGenerator()._take(30000)
    # Class 1 mixes the waves peaking at positions 7 and 15: mean 3 there.
    m = X[y == 0].mean(0)
    assert abs(m[6] - 3) < 0.1 and abs(m[14] - 3) < 0.1 and abs(m[10] - 2) < 0.1


# ------------------------------------------------------------------ evaluation
@pytest.mark.parametrize("name", ["AgrawalGenerator", "LEDGeneratorDrift", "RandomTreeGenerator", "WaveformGenerator"])
def test_prequential_fast_and_slow_paths_agree(name):
    s = getattr(G, name)()
    fast = prequential_evaluation(s, HoeffdingTree(s.get_schema()), max_instances=3000, optimise=True)
    slow = prequential_evaluation(s, HoeffdingTree(s.get_schema()), max_instances=3000, optimise=False)
    assert fast.cumulative.accuracy() == slow.cumulative.accuracy()


def test_hyperplane_regression_is_linear_in_x():
    X, y = G.HyperPlaneRegression(noise_percentage=0)._take(2000)
    coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    assert res[0] < 1e-12 * len(y) and np.all((coef >= 0) & (coef <= 100))


# ------------------------------------------------------------------ drift streams
def test_abrupt_drift_switches_after_position():
    s = D.DriftStream(stream=[
        G.STAGGERGenerator(classification_function=1), D.AbruptDrift(position=1000),
        G.STAGGERGenerator(classification_function=3),
    ])
    X, y = s._take(2000)
    f1 = (X[:, 0] == 0) & (X[:, 1] == 0)
    f3 = X[:, 0] >= 1
    assert np.array_equal(y[:1000] == 1, f1[:1000])
    assert np.array_equal(y[1000:] == 1, f3[1000:])
    s.restart()
    X2 = np.array([s.next_instance().x for _ in range(2000)])
    assert np.array_equal(X, X2)


def test_gradual_drift_follows_the_sigmoid():
    s = D.DriftStream(stream=[G.SEA(), D.GradualDrift(position=20000, width=4000), G.SEA(function=3)])
    counts = s._replay(40000)
    n = np.arange(1, 40001)
    expected = 1 / (1 + np.exp(-4 * (n - 20000) / 4000))
    for lo in range(10000, 30000, 2000):
        got = (counts[lo:lo + 2000] == 1).mean()
        # binomial sd over 2000 draws <= 0.0112: 4 sd tolerance
        assert abs(got - expected[lo:lo + 2000].mean()) < 0.045, lo
    linear = D.DriftStream(stream=[G.SEA(), D.GradualDrift(start=100, end=200, transition_function="linear"), G.SEA()])
    leaves = linear._replay(300)
    assert np.all(leaves[:100] == 0) and np.all(leaves[200:] == 1)


def test_range_form_counts_and_length():
    s = D.DriftStream(stream=[
        D.Concept(G.SEA(function=1), num_instances=1000), D.AbruptDrift(),
        D.Concept(G.SEA(function=3), num_instances=500),
    ])
    assert s.length == 1500 and s.get_concept_counts() == [1000, 500]
    assert str(s.get_drifts()[0]) == "AbruptDrift(position=1000)"
    X, y = s._take(None)
    assert len(y) == 1500 and not s.has_more_instances()
    r = prequential_evaluation(s, NaiveBayes(s.get_schema()), max_instances=None)
    assert 50 < r.cumulative.accuracy() <= 100


def test_drift_stream_errors():
    with pytest.raises(ValueError):
        D.DriftStream(stream=[G.SEA(), D.AbruptDrift(), G.SEA()])
    with pytest.raises(ValueError):
        D.DriftStream(stream=[D.Concept(G.SEA(), 10), D.AbruptDrift(), G.SEA()])
    with pytest.raises(ValueError):
        D.DriftStream(stream=[G.SEA(), D.AbruptDrift(position=10), G.STAGGERGenerator()])
    with pytest.raises(ValueError):
        D.GradualDrift(position=100)
    with pytest.raises(NotImplementedError):
        D.DriftStream(CLI="-s generators.SEAGenerator")


def test_recurrent_concept_drift_stream():
    s = D.RecurrentConceptDriftStream([G.SEA(function=1), G.SEA(function=3)], max_recurrences_per_concept=2,
                                      transition_type_template=D.AbruptDrift(position=1000))
    assert [c["end"] for c in s.concept_info] == [1000, 2000, 3000, 4000]
    assert s.get_num_drifts() == 3
    seeds = [c.instance_random_seed for c in s.stream[0::2]]
    assert seeds == [1, 1, 2, 2]


def test_drift_stream_fast_and_slow_paths_agree():
    def build():
        return D.DriftStream(stream=[G.AgrawalGenerator(classification_function=1), D.GradualDrift(position=2000, width=500),
                                     G.AgrawalGenerator(classification_function=3)])
    s = build()
    fast = prequential_evaluation(s, HoeffdingTree(s.get_schema()), max_instances=4000, optimise=True)
    slow = prequential_evaluation(s, HoeffdingTree(s.get_schema()), max_instances=4000, optimise=False)
    assert fast.cumulative.accuracy() == slow.cumulative.accuracy()


# ------------------------------------------------------------------ statistics vs CapyMOA
@pytest.mark.parametrize(
    "name, kwargs, nb_gap",
    [
        # Measured with seed 1 on 20 000 rows (results/generators_raw.csv):
        # NB accuracy ours/capy SEA 87.88/87.93, Waveform 80.85/80.52, LED 74.31/73.43;
        # KS max 0.014 / 0.015 / 0.012 (CapyMOA vs itself: 0.009 / 0.013 / 0.012).
        ("SEA", {}, 1.5),
        ("WaveformGenerator", {}, 1.5),
        ("LEDGenerator", {}, 2.0),
    ],
)
def test_statistically_equivalent_to_capymoa(capymoa, name, kwargs, nb_gap):
    from scipy.stats import ks_2samp

    n = 20000
    ours = getattr(G, name)(**kwargs)
    theirs = getattr(capymoa["generator"], name)(**kwargs)
    Xo, yo = ours._take(n)
    rows = [theirs.next_instance() for _ in range(n)]
    Xc = np.array([r.x for r in rows])
    yc = np.array([r.y_index for r in rows])
    # The 5% critical value of the two-sample KS statistic at n = m = 20 000 is 0.0136;
    # 0.03 leaves room for the max over up to 24 features.
    assert max(ks_2samp(Xo[:, j], Xc[:, j]).statistic for j in range(Xo.shape[1])) < 0.03
    k = ours.get_schema().get_num_classes()
    assert np.max(np.abs(np.bincount(yo, minlength=k) - np.bincount(yc, minlength=k))) / n < 0.015
    from fugaxml.stream import _ArrayStream

    s = ours.get_schema()
    acc = [
        prequential_evaluation(_ArrayStream(X.copy(), y.astype(np.uint32), s), NaiveBayes(s), max_instances=n).cumulative.accuracy()
        for X, y in ((Xo, yo), (Xc, yc))
    ]
    assert abs(acc[0] - acc[1]) < nb_gap
