"""SEED, OPTWIN, STUDD and the data-drift detectors, compared with CapyMOA.

The tolerances below come from measurements (see REPORT.md / DECISIONS.md);
the measured value is stated next to each one.
"""
import importlib
import pickle
import warnings

import numpy as np
import pytest

import fugaxml as rs
import fugaxml.drift.detectors as rd


@pytest.fixture(scope="module")
def capymoa():
    """CapyMOA's detector module, or skip."""
    try:
        return importlib.import_module("capymoa.drift.detectors")
    except Exception as e:  # noqa: BLE001  (missing package, missing JVM, ...)
        pytest.skip(f"CapyMOA not usable here: {e}")


# ------------------------------------------------------------------ error streams
def _bernoulli(rng, segments):
    return np.concatenate([(rng.random(n) < p).astype(float) for n, p in segments])


def _segment_streams(n_streams=4):
    rng = np.random.default_rng(0)
    segments = [(3000, 0.1), (2000, 0.6), (3000, 0.2), (2000, 0.05), (2000, 0.5)]
    return [_bernoulli(rng, segments) for _ in range(n_streams)]


def _long_streams(n_streams=2, seed=1):
    """120 000 to 200 000 values with abrupt changes at random places."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_streams):
        segments, total, target = [], 0, int(rng.integers(120_000, 200_001))
        while total < target:
            n = int(rng.integers(500, 30_000))
            segments.append((n, rng.uniform(0.02, 0.9)))
            total += n
        out.append(_bernoulli(rng, segments))
    return out


def _changing_streams(n_streams=6, seed=11):
    """Bernoulli streams of 20 000 to 60 000 values with abrupt changes at
    known places: (stream, [(position, old rate, new rate), ...])."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_streams):
        segments, total, target = [], 0, int(rng.integers(20_000, 60_001))
        while total < target:
            n = int(rng.integers(1500, 12_000))
            segments.append((n, rng.uniform(0.02, 0.6)))
            total += n
        starts = np.cumsum([0] + [n for n, _ in segments])[1:-1]
        changes = [(int(c), segments[i][1], segments[i + 1][1]) for i, c in enumerate(starts)]
        out.append((_bernoulli(rng, segments), changes))
    return out


def _detection_quality(detections, changes, delay=1000):
    """(increases of at least 0.1 detected within `delay`, increases of at
    least 0.1, detections farther than `delay` from every change)."""
    found = total = false = 0
    for hits, ch in zip(detections, changes):
        hits = np.asarray(hits)
        for c, old, new in ch:
            if new - old >= 0.1:
                total += 1
                found += bool(np.any((hits > c) & (hits <= c + delay)))
        near = np.zeros(len(hits), dtype=bool)
        for c, _, _ in ch:
            near |= (hits > c) & (hits <= c + delay)
        false += int((~near).sum())
    return found, total, false


def _gradual_streams(n_streams=3, seed=2):
    """The error rate moves linearly between plateaus; the last one is a slow sinusoid."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_streams):
        parts, level = [], rng.uniform(0.05, 0.3)
        for _ in range(6):
            parts.append(np.full(int(rng.integers(2000, 6000)), level))
            new = rng.uniform(0.05, 0.8)
            parts.append(np.linspace(level, new, int(rng.integers(500, 4000))))
            level = new
        p = np.concatenate(parts)
        if k == n_streams - 1:
            p = 0.35 + 0.3 * np.sin(np.arange(40_000) / 3000.0)
        out.append((rng.random(len(p)) < p).astype(float))
    return out


def _real_streams(n_streams=2, seed=5):
    """Real-valued input (not 0/1): changes of mean and of spread."""
    rng = np.random.default_rng(seed)
    segments = [(2500, 0.2, 0.1), (2500, 0.5, 0.1), (2000, 0.5, 0.4), (2500, 0.1, 0.05), (1500, 0.6, 0.2)]
    return [np.concatenate([rng.normal(mu, sd, n) for n, mu, sd in segments]) for _ in range(n_streams)]


def _stationary_stream():
    """150 000 values without change and a small one at the end: the window grows very long."""
    rng = np.random.default_rng(9)
    return _bernoulli(rng, [(150_000, 0.3), (10_000, 0.36)])


def _feed(detector, stream):
    for v in stream:
        detector.add_element(float(v))
    return detector


# ------------------------------------------------------------------ SEED
SEED_CONFIGS = [
    {},
    {"delta": 0.01},
    {"delta": 0.2, "block_size": 64},
    {"block_size": 256, "compress_term": 50},
    {"epsilon_prime": 0.0025, "alpha": 0.2, "compress_term": 100},
    {"delta": 0.001, "block_size": 100, "epsilon_prime": 0.005, "alpha": 0.5, "compress_term": 60},
]


@pytest.mark.parametrize("config", SEED_CONFIGS, ids=lambda c: ",".join(f"{k}={v}" for k, v in c.items()) or "default")
def test_seed_gives_capymoa_detections(capymoa, config):
    """Same detection positions as MOA's SEED on 12 streams per configuration
    (up to 200 000 values, abrupt and gradual changes, real-valued input)."""
    streams = _segment_streams() + _long_streams() + _gradual_streams() + _real_streams() + [_stationary_stream()]
    total = 0
    for stream in streams:
        ours, theirs = _feed(rd.SEED(**config), stream), _feed(capymoa.SEED(**config), stream)
        assert ours.detection_index == list(theirs.detection_index)
        assert ours.warning_index == list(theirs.warning_index) == []
        total += len(theirs.detection_index)
    assert total >= 30


def test_seed_interface_and_pickle():
    stream = _segment_streams(1)[0]
    d = _feed(rd.SEED(), stream)
    assert any(3000 < i <= 3300 for i in d.detection_index) and any(10000 < i <= 10300 for i in d.detection_index)
    assert all(i % 32 == 0 for i in d.detection_index) and d.idx == len(stream)
    assert d.get_params()["block_size"] == 32 and "SEED" in str(d) and not d.detected_warning()
    first = list(d.detection_index)
    d.reset(clean_history=True)
    assert _feed(d, stream).detection_index == first
    with pytest.raises(ValueError):
        rd.SEED(delta=0.0)
    a = rs.Detector("seed", block_size=64.0)
    head = a.update_many(stream[:5000])
    b = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(a.update_many(stream[5000:]), b.update_many(stream[5000:]))
    np.testing.assert_array_equal(rs.Detector("seed", block_size=64.0).update_many(stream)[: len(head)], head)


# ------------------------------------------------------------------ OPTWIN
OPTWIN_CONFIGS = [
    {},
    {"rigor": 0.1, "drift_confidence": 0.9},
    {"w_length_min": 50, "w_length_max": 500, "rigor": 0.8},
]
_optwin_cache: dict = {}


def _capymoa_optwin(capymoa, config):
    """CapyMOA's OPTWIN takes seconds to build its tables: one per configuration."""
    key = repr(config)
    if key not in _optwin_cache:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _optwin_cache[key] = capymoa.OPTWIN(**config)
    d = _optwin_cache[key]
    d.reset(clean_history=True)
    return d


def _tables(capymoa_optwin):
    return ([int(c) for c in capymoa_optwin.opt_cut], [float(v) for v in capymoa_optwin.opt_phi],
            [float(v) for v in capymoa_optwin.t_stats], [float(v) for v in capymoa_optwin.t_stats_warning])


# Measured on `_changing_streams()` plus the four `_segment_streams()` (22 increases of at least 0.1):
# (increases detected within 1000, detections farther than 1000 from every change), ours / CapyMOA.
#   default:                         (19, 149) / (6, 14)
#   rigor 0.1, drift_confidence 0.9: (22, 538) / (21, 182)
#   w_length 50..500, rigor 0.8:     (18, 123) / (7, 9)
# CapyMOA misses most changes because its statistics stop describing the window once it is full;
# that also silences it on long stable stretches, so it raises fewer false alarms (on stationary
# Bernoulli streams of 40 000 values, rates 0.05 / 0.1, default config: ours 116 / 19, CapyMOA
# 45 / 14). The allowed excess of false alarms below is the measured one plus about 10 %.
OPTWIN_EXTRA_FALSE_ALARMS = [150, 400, 130]


@pytest.mark.parametrize("config,extra_false", list(zip(OPTWIN_CONFIGS, OPTWIN_EXTRA_FALSE_ALARMS)),
                         ids=lambda c: ",".join(f"{k}={v}" for k, v in c.items()) or "default" if isinstance(c, dict) else str(c))
def test_optwin_tables_match_and_detection_against_capymoa(capymoa, config, extra_false):
    theirs = _capymoa_optwin(capymoa, config)
    ours = rd.OPTWIN(**config)
    # Pre-computed tables: identical cuts; thresholds from our own Student-t
    # and F quantiles (measured: at most 2.1e-12 relative from SciPy's).
    cut, phi, t_stats, t_warning = ours._det.optwin_tables()
    c_cut, c_phi, c_t, c_tw = _tables(theirs)
    assert cut == c_cut
    for mine, ref in ((phi, c_phi), (t_stats, c_t), (t_warning, c_tw)):
        np.testing.assert_allclose(mine, ref, rtol=1e-10, atol=0)
    # Until the window first fills, both see the same statistics: same detections.
    for stream in _real_streams(3):
        head = stream[: config.get("w_length_max", 1000)]
        assert _feed(rd.OPTWIN(**config), head).detection_index == list(_feed(_capymoa_optwin(capymoa, config), head).detection_index)
    data = _changing_streams() + [(s, [(3000, 0.1, 0.6), (5000, 0.6, 0.2), (8000, 0.2, 0.05), (10000, 0.05, 0.5)])
                                  for s in _segment_streams()]
    changes = [c for _, c in data]
    o_found, total, o_false = _detection_quality([_feed(rd.OPTWIN(**config), s).detection_index for s, _ in data], changes)
    c_found, _, c_false = _detection_quality([list(_feed(_capymoa_optwin(capymoa, config), s).detection_index) for s, _ in data], changes)
    print(f"OPTWIN {config}: increases detected {o_found}/{total} (CapyMOA {c_found}), false alarms {o_false} (CapyMOA {c_false})")
    assert o_found >= c_found
    assert o_false <= c_false + extra_false


def test_optwin_cuts_when_fsolve_takes_another_root(capymoa):
    """With `w_length_min` < 30 CapyMOA's `fsolve` starts left of the maximum
    of the test function and returns other cuts (measured: 14 of the 291
    window lengths of this configuration); ours is the largest root."""
    config = {"rigor": 2.0, "w_length_max": 300, "w_length_min": 10}
    tables = _tables(_capymoa_optwin(capymoa, config))
    own = rs.Detector("optwin", **{k: float(v) for k, v in config.items()}).optwin_tables()
    different = sum(a != b for a, b in zip(own[0], tables[0]))
    assert 0 < different <= 20
    # Where they differ, ours is the larger cut (the largest root) or CapyMOA fell back to the middle.
    assert all(a > b or b == i // 2 + 1 for i, (a, b) in enumerate(zip(own[0], tables[0])) if a != b)


def test_optwin_interface_default_statistics_and_pickle():
    stream = _segment_streams(1)[0]
    fixed = rd.OPTWIN(w_length_max=400)
    _feed(fixed, stream)
    # Error 0.1 -> 0.6 at 3000 and 0.05 -> 0.5 at 10000 (OPTWIN only signals increases).
    assert any(3000 < i <= 3200 for i in fixed.detection_index), fixed.detection_index
    assert any(10000 < i <= 10200 for i in fixed.detection_index), fixed.detection_index
    assert len(fixed.drift_type) == len(fixed.detection_index) + len(fixed.warning_index)
    assert set(fixed.drift_type) <= {"t", "f"} and fixed.warning_index
    assert fixed.get_params() == {"rigor": 0.5, "drift_confidence": 0.999, "warning_confidence": 0.9,
                                  "w_length_max": 400, "w_length_min": 30}
    first = list(fixed.detection_index)
    fixed.reset(clean_history=True)
    assert fixed.drift_type == [] and _feed(fixed, stream).detection_index == first
    with pytest.raises(NotImplementedError):
        rd.OPTWIN(empty_w=False)
    with pytest.raises(ValueError):
        rd.OPTWIN(w_length_max=20)
    a = rs.Detector("optwin", w_length_max=300.0)
    a.update_many(stream[:5000])
    b = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(a.update_many(stream[5000:]), b.update_many(stream[5000:]))
    with pytest.raises(ValueError, match="only the 'optwin'"):
        rs.Detector("ddm").optwin_tables()


# ------------------------------------------------------------------ STUDD
class _Centroid:
    """Deterministic student usable with both libraries: nearest class centroid."""

    def __init__(self, schema, n_classes=2, n_features=4):
        self.schema, self.sum, self.n = schema, np.zeros((n_classes, n_features)), np.zeros(n_classes)

    def predict(self, instance):
        if self.n.sum() == 0:
            return None
        d = ((self.sum / np.maximum(self.n, 1)[:, None] - np.asarray(instance.x)) ** 2).sum(1)
        d[self.n == 0] = np.inf
        return int(np.argmin(d))

    def train(self, instance):
        self.sum[instance.y_index] += np.asarray(instance.x)
        self.n[instance.y_index] += 1


def _studd_data(seed, kind, n=6000):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 4))
    if kind == "teacher-changes":
        t = np.where(np.arange(n) < n // 2, X[:, 0] + X[:, 1] > 0, X[:, 0] - X[:, 2] > 0.5)
    else:
        X[n // 2:] += np.array([2.0, -1.0, 0.0, 0.0])
        t = X[:, 0] * X[:, 1] > 0
    # The teacher abstains now and then: those elements are ignored.
    return X, [None if i % 97 == 5 else int(v) for i, v in enumerate(t)]


_STUDD_SCHEMA = dict(features=["a", "b", "c", "d", "class"], target="class", categories={"class": ["0", "1"]})


@pytest.mark.parametrize("student", ["centroid", "NaiveBayes"])
def test_studd_matches_capymoa(capymoa, student):
    """Same agreement signal, detections and warnings as CapyMOA's STUDD when
    the student is the same model (a Python stub, or Naive Bayes)."""
    import capymoa.classifier as cc
    import capymoa.stream as cs

    import fugaxml.classifier as rc
    import fugaxml.stream as rstream

    ours_schema, their_schema = rstream.Schema.from_custom(**_STUDD_SCHEMA), cs.Schema.from_custom(**_STUDD_SCHEMA)
    detections = 0
    for kind in ("teacher-changes", "inputs-shift"):
        for name, min_n in (("ADWIN", 500), ("DDM", 50), ("HDDMAverage", 500)):
            X, predictions = _studd_data(1, kind)
            if student == "centroid":
                sa, sb = _Centroid(ours_schema), _Centroid(their_schema)
            else:
                sa, sb = getattr(rc, student)(ours_schema), getattr(cc, student)(their_schema)
            a = rd.STUDD(student=sa, min_n_instances=min_n, detector=getattr(rd, name)())
            b = capymoa.STUDD(student=sb, min_n_instances=min_n, detector=getattr(capymoa, name)())
            for x, p in zip(X, predictions):
                a.add_element(x, p)
                b.add_element(x, p)
            assert a.idx == b.idx and list(a.data) == [float(v) for v in b.data]
            assert a.detection_index == list(b.detection_index) and a.warning_index == list(b.warning_index)
            detections += len(a.detection_index)
    assert detections >= 4


def test_studd_interface():
    import fugaxml.classifier as rc
    import fugaxml.stream as rstream

    schema = rstream.Schema.from_custom(**_STUDD_SCHEMA)
    X, predictions = _studd_data(3, "teacher-changes")
    d = rd.STUDD(student=rc.NaiveBayes(schema), min_n_instances=200)
    assert isinstance(d.detector, rd.ADWIN) and str(d) == "STUDD"
    for x, p in zip(X, predictions):
        d.add_element(rstream.LabeledInstance.from_array(schema, x, 0) if p == 1 else x, p)
        assert d.detected_change() == (bool(d.detection_index) and d.detection_index[-1] == d.detector.idx)
    assert d.idx == sum(p is not None for p in predictions) and len(d.data) == d.idx - 199
    assert any(i > 2800 for i in d.detection_index), d.detection_index
    d.reset(clean_history=True)
    assert d.idx == 0 and d.detection_index == [] and not d.detected_change()


# ------------------------------------------------------------------ data-drift detectors
def _scenarios(categorical=False):
    """(reference, stream) pairs: sizes, number of features, ties and kinds of change."""
    rng = np.random.default_rng(123)
    out = []
    for n_ref, nf, kind in [(200, 1, "none"), (200, 2, "shift"), (37, 1, "shift"), (150, 2, "ties"), (64, 2, "small"),
                            (300, 3, "scale")]:
        n = 160
        ref = rng.normal(0, 1, (n_ref, nf))
        late = {"none": (0.0, 1.0), "shift": (1.5, 1.0), "ties": (0.8, 1.0), "small": (0.4, 1.0), "scale": (0.0, 3.0)}[kind]
        s = np.vstack([rng.normal(0, 1, (n // 2, nf)), rng.normal(late[0], late[1], (n - n // 2, nf))])
        if kind == "ties":
            ref, s = np.round(ref, 1), np.round(s, 1)
        if categorical:
            ref, s = np.clip(np.round(ref * 1.5), -3, 3), np.clip(np.round(s * 1.5), -3, 3)
        out.append((ref, s))
    return out


DATA_DRIFT = {
    "KolmogorovSmirnov": [{"window_size": 50}, {"window_size": 20}, {"window_size": 50, "alternative": "less"},
                          {"window_size": 60, "alternative": "greater"},
                          {"window_size": 40, "method": "exact", "correction": "none", "alpha": 0.01}],
    "CramerVonMises": [{"window_size": 50}, {"window_size": 12}, {"window_size": 80, "method": "asymptotic",
                                                                  "correction": "none"}],
    "AndersonDarling": [{"window_size": 50}, {"window_size": 20}, {"window_size": 30, "correction": "none", "alpha": 0.01}],
    "ChiSquare": [{"window_size": 50}, {"window_size": 20}, {"window_size": 30, "correction": "none"}],
    "PSI": [{"window_size": 50}, {"window_size": 50, "num_bins": 5, "threshold": 0.1}, {"window_size": 80, "num_bins": 20}],
    "KLDivergence": [{"window_size": 50}, {"window_size": 50, "num_bins": 5, "threshold": 0.05},
                     {"window_size": 80, "num_bins": 20}],
    "JensenShannon": [{"window_size": 50}, {"window_size": 50, "num_bins": 5, "threshold": 0.2},
                      {"window_size": 80, "num_bins": 20}],
    "Hellinger": [{"window_size": 50}, {"window_size": 50, "num_bins": 5, "threshold": 0.2},
                  {"window_size": 80, "num_bins": 20}],
    "Wasserstein": [{"window_size": 50}, {"window_size": 20}, {"window_size": 50, "threshold": 0.2}],
    "EnergyDistance": [{"window_size": 50}, {"window_size": 20}, {"window_size": 50, "threshold": 0.2}],
    "BNDM": [{"window_size": 50}, {"window_size": 20}, {"window_size": 50, "const": 0.5, "max_depth": 4, "threshold": 0.3}],
    "D3": [{"window_size": 50, "seed": 0}, {"window_size": 100, "seed": 7, "n_splits": 3, "threshold": 0.6}],
}
# Largest absolute difference allowed in the statistic and in the p-value.
# Measured over the comparison of REPORT.md (6 592 to 9 968 results per
# detector): at most 1.3e-12 (BNDM's similarity; 8.7e-13 for the exact
# Kolmogorov-Smirnov p-value with samples of different size).
DATA_DRIFT_TOLERANCE = 1e-9


@pytest.mark.parametrize("name", list(DATA_DRIFT))
def test_data_drift_detectors_match_capymoa(capymoa, name):
    """Statistic, p-value, per-feature and overall decisions and detection
    positions equal to CapyMOA's at every step of every stream."""
    if name == "D3":
        pytest.importorskip("sklearn")
    results = drifts = 0
    for config in DATA_DRIFT[name]:
        for ref, stream in _scenarios(categorical=name == "ChiSquare"):
            ours, theirs = getattr(rd, name)(**config), getattr(capymoa, name)(**config)
            ours.fit(ref)
            theirs.fit(ref)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for x in stream:
                    ours.add_element(x)
                    theirs.add_element(x)
                    a, b = ours.result, theirs.result
                    assert (a is None) == (b is None)
                    if a is None:
                        continue
                    results += 1
                    assert abs(a.statistic - b.statistic) <= DATA_DRIFT_TOLERANCE
                    assert (a.p_value is None) == (b.p_value is None) and (a.distance is None) == (b.distance is None)
                    if b.p_value is not None:
                        assert abs(a.p_value - b.p_value) <= DATA_DRIFT_TOLERANCE
                    assert a.is_drift == bool(b.is_drift)
                    if b.feature_is_drift is not None:
                        assert a.feature_is_drift == {k: bool(v) for k, v in b.feature_is_drift.items()}
                        assert a.feature_statistics.keys() == b.feature_statistics.keys()
                    drifts += a.is_drift
            assert ours.detection_index == list(theirs.detection_index) and ours.idx == theirs.idx
            assert ours.get_params() == theirs.get_params()
    assert results > 500 and 0 < drifts < results


def test_mmd_statistic_matches_capymoa_and_p_values_agree(capymoa):
    """The MMD statistic is deterministic and must coincide; the p-value is a
    permutation estimate that CapyMOA does not seed, so only its level is
    compared (200 permutations: standard error of a p-value <= 0.035)."""
    diffs, decisions = [], []
    for ref, stream in _scenarios()[:5]:
        for config in ({"window_size": 50, "n_permutations": 200}, {"window_size": 30, "sigma": 2.0, "n_permutations": 200}):
            ours, theirs = rd.MMD(seed=1, **config), capymoa.MMD(**config)
            ours.fit(ref)
            theirs.fit(ref)
            for i, x in enumerate(stream):
                ours.add_element(x)
                if i % 8 == 0 or ours.result is None:  # CapyMOA's test is slow: compare every 8th step
                    theirs.add_element(x)
                else:
                    theirs._window.append(np.asarray(x).ravel())
                    theirs.idx += 1
                    continue
                a, b = ours.result, theirs.result
                assert (a is None) == (b is None)
                if a is not None:
                    # measured: identical (difference 0.0) in the 145 results compared
                    assert abs(a.statistic - b.statistic) <= 1e-12 and a.distance == a.statistic
                    diffs.append(a.p_value - b.p_value)
                    decisions.append(a.is_drift == b.is_drift)
    diffs = np.array(diffs)
    assert len(diffs) > 100
    # measured in one run (CapyMOA's permutations are not seeded): mean
    # difference 0.0074, largest 0.114, 144 of 145 decisions equal
    assert abs(diffs.mean()) < 0.03 and np.abs(diffs).max() < 0.25 and np.mean(decisions) > 0.9


def test_data_drift_interface():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, (120, 2))
    d = rd.KolmogorovSmirnov(window_size=30)
    assert d.REQUIRES_FIT and d.IS_UNIVARIATE and not d.is_fitted and d.result is None
    with pytest.raises(RuntimeError):
        d.add_element([0.0, 0.0])
    with pytest.raises(RuntimeError):
        d.compare(ref)
    d.fit(ref, feature_names=["u", "v"])
    assert d.is_fitted and d.n_features == 2 and d.feature_names == ["u", "v"] and d.window_size == 30
    for x in rng.normal(0, 1, (29, 2)):
        d.add_element(x)
    assert d.result is None and d.detected_change() is False
    d.add_element([0.1, -0.1])
    r = d.result
    assert isinstance(r, rd.DataDriftResult) and set(r.feature_p_values) == {"u", "v"} and not r.is_drift
    assert r.statistic == max(r.feature_statistics.values()) and r.p_value == min(r.feature_p_values.values())
    for x in rng.normal(3, 1, (30, 2)):
        d.add_element(x)
    assert d.detected_change() and d.detection_index and d.detection_index[-1] == d.idx == 60
    assert d.result.feature_is_drift == {"u": True, "v": True}
    # compare() is a one-shot test that leaves the history alone.
    history = list(d.detection_index)
    assert d.compare(rng.normal(0, 1, (40, 2))).is_drift is False and d.detection_index == history
    with pytest.raises(ValueError):
        d.add_element([1.0])
    with pytest.raises(ValueError):
        d.compare(np.zeros((5, 3)))
    d.reset()
    assert d.is_fitted and d.result is None and d.detection_index == history
    d.reset(clean_history=True)
    assert not d.is_fitted and d.detection_index == [] and d.idx == 0
    # Bonferroni: a p-value between alpha / n_features and alpha is a drift only without correction.
    x_ref, x_test = rng.normal(0, 1, (200, 4)), rng.normal(0, 1, (60, 4))
    both = [rd.KolmogorovSmirnov(60, correction=c) for c in ("bonferroni", "none")]
    for k in both:
        k.fit(x_ref)
    base = x_test.copy()
    for shift in np.arange(0.0, 1.0, 0.01):  # the first shift of feature 0 that lands in between
        x_test = base.copy()
        x_test[:, 0] += shift
        p = both[0].compare(x_test).p_value
        if p < 0.05:
            break
    assert 0.05 / 4 < p < 0.05, p
    assert not both[0].compare(x_test).is_drift and both[1].compare(x_test).is_drift
    # Auto-fit: the first observations are the reference.
    a = rd.Wasserstein(window_size=20, auto_fit_samples=50)
    for x in rng.normal(0, 1, 69):
        a.add_element(x)
    assert a.is_fitted and a.X_ref.shape == (50, 1) and a.result is None and a.idx == 69
    a.add_element(0.0)
    assert a.result is not None and a.result.p_value is None and a.result.feature_p_values is None
    for x in rng.normal(4, 1, 20):
        a.add_element(x)
    assert a.detected_change() and a.result.statistic > 3
    a.reset(clean_history=True)
    assert not a.is_fitted
    a.add_element(0.0)  # collecting the reference again
    assert a.idx == 1 and not a.is_fitted
    # A DataFrame gives the feature names.
    pd = pytest.importorskip("pandas")
    e = rd.PSI(window_size=10)
    e.fit(pd.DataFrame({"x": rng.normal(size=50), "y": rng.normal(size=50)}))
    assert e.feature_names == ["x", "y"] and "PSI(" in str(e)


def test_data_drift_parameter_errors_and_unsupported_options():
    for bad in (dict(window_size=0), dict(window_size=10, alpha=0.0), dict(window_size=10, correction="fdr"),
                dict(window_size=10, auto_fit_samples=0)):
        with pytest.raises(ValueError):
            rd.KolmogorovSmirnov(**bad)
    with pytest.raises(ValueError):
        rd.KolmogorovSmirnov(10, alternative="both")
    with pytest.raises(NotImplementedError):
        rd.KolmogorovSmirnov(10, method="asymp")
    big = rd.KolmogorovSmirnov(10)
    big.fit(np.arange(10_001, dtype=float))
    with pytest.raises(NotImplementedError):
        big.compare(np.arange(10.0))
    # One-sided asymptotic p-value (closed form) is available.
    one = rd.KolmogorovSmirnov(10, alternative="greater", method="asymp")
    one.fit(np.arange(100.0))
    assert 0.0 < one.compare(np.arange(10.0) + 50).p_value <= 1.0
    with pytest.raises(ValueError):
        rd.CramerVonMises(10, method="fast")
    with pytest.raises(ValueError):
        rd.AndersonDarling(10).fit(np.zeros((20, 60)))  # alpha / n_features below the p-value floor
    for cls in (rd.PSI, rd.KLDivergence, rd.JensenShannon, rd.Hellinger):
        with pytest.raises(ValueError):
            cls(10, num_bins=0)
        with pytest.raises(ValueError):
            cls(10, threshold=0.0)
    with pytest.raises(ValueError):
        rd.JensenShannon(10, threshold=1.5)
    with pytest.raises(ValueError):
        rd.BNDM(10, threshold=1.0)
    with pytest.raises(ValueError):
        rd.MMD(1)
    with pytest.raises(ValueError):
        rd.MMD(10).fit(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        rd.ChiSquare(5).fit(np.zeros((0, 1)))
    m = rd.MMD(20, seed=3, n_permutations=50)
    assert not m.IS_UNIVARIATE
    rng = np.random.default_rng(1)
    m.fit(rng.normal(0, 1, (60, 3)))
    far = m.compare(rng.normal(2, 1, (20, 3)))
    assert far.is_drift and far.p_value == 1 / 51 and far.feature_statistics is None
    # A custom kernel is used as given.
    lin = rd.MMD(20, kernel=lambda X, Y: X @ Y.T, seed=3)
    lin.fit(rng.normal(0, 1, (60, 3)))
    assert lin.compare(rng.normal(2, 1, (20, 3))).statistic > 1.0
    # Categorical data may be strings.
    c = rd.ChiSquare(window_size=40)
    c.fit(np.array(["a", "b"] * 50))
    assert not c.compare(np.array(["a", "b"] * 20)).is_drift
    assert c.compare(np.array(["a"] * 38 + ["c"] * 2)).is_drift
