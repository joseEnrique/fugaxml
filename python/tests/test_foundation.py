"""Foundation models from Python. Uses the tiny random Chronos-format model
of the Rust tests, so nothing is downloaded; the test of the real pretrained
model runs with FUGAXML_NETWORK_TESTS=1."""

import importlib.util
import json
import os

import numpy as np
import pytest

from fugaxml.classifier import NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import FoundationModel, OnlineTransferLearner
from fugaxml.regressor import FIMTDD
from fugaxml.stream import NumpyStream

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "fugaxml-foundation", "tests", "fixtures")
TINY = os.path.join(FIXTURES, "tiny-chronos")


HAS_TORCH = importlib.util.find_spec("chronos") is not None
BACKENDS = ["candle", pytest.param("torch", marks=pytest.mark.skipif(not HAS_TORCH, reason="needs chronos-forecasting"))]


@pytest.fixture(scope="module", params=BACKENDS)
def encoder(request):
    return FoundationModel.from_pretrained(TINY, backend=request.param)


def windows(n=600, width=24, seed=0):
    """Class 1 windows oscillate, class 0 windows trend: only the shape differs."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    t = np.arange(width)
    level = rng.uniform(5, 50, (n, 1))
    wave = level + level * 0.5 * np.sin(t / 1.5 + rng.uniform(0, 6, (n, 1)))
    trend = level + level * 0.04 * t * rng.choice([-1, 1], (n, 1))
    X = np.where(y[:, None] == 1, wave, trend) + rng.normal(0, 0.05, (n, width))
    return X, y


def test_info_and_reference_embedding(encoder):
    info = encoder.info
    assert info["architecture"] == "chronos-t5" and info["device"] == "cpu" and info["n_parameters"] == 11520
    assert encoder.capabilities == ["embedding", "forecasting"] and encoder.embedding_dim == 16
    ref = json.load(open(os.path.join(FIXTURES, "tiny-chronos.json")))
    np.testing.assert_allclose(encoder.embed(ref["series"]), ref["pooled_embedding"], atol=1e-4)


def test_batch_embedding_equals_row_by_row(encoder):
    X, _ = windows(20)
    batch = encoder.embed(X)
    assert batch.shape == (20, 16)
    np.testing.assert_allclose(batch, np.stack([encoder.embed(row) for row in X]), atol=1e-6)


def test_forecast(encoder):
    series = np.sin(np.arange(60) / 5) + 2
    a = encoder.forecast(series, prediction_length=8, num_samples=5, seed=3)
    assert a.shape == (5, 8) and np.isfinite(a).all()
    np.testing.assert_array_equal(a, encoder.forecast(series, 8, 5, seed=3))
    if encoder.info["backend"] == "candle":  # torch feeds its forecast back for longer horizons
        with pytest.raises(ValueError):
            encoder.forecast(series, prediction_length=9)


def test_errors(encoder, tmp_path):
    with pytest.raises(ValueError, match="row 1"):
        encoder.embed(np.array([[1.0, 2.0], [np.nan, 1.0]]))
    with pytest.raises(ValueError, match="SHA-256"):
        FoundationModel.from_pretrained(TINY, sha256="00", backend="candle")
    with pytest.raises(OSError, match="offline"):
        FoundationModel.from_pretrained("amazon/chronos-t5-tiny", cache_dir=tmp_path, offline=True, backend="candle")
    with pytest.raises(ValueError, match="device"):
        FoundationModel.from_pretrained(TINY, device="cuda", backend="candle")
    with pytest.raises(ValueError, match="backend"):
        FoundationModel.from_pretrained(TINY, backend="onnx")


def test_online_transfer_classifier(encoder, tmp_path):
    X, y = windows()
    stream = NumpyStream(X, y)
    learner = OnlineTransferLearner(stream.get_schema(), encoder, NaiveBayes)
    result = prequential_evaluation(stream, learner)
    accuracy = result.cumulative.accuracy()
    assert accuracy > 85, accuracy

    # Embedding the stream first and running the native loop is the same experiment.
    embedded = NumpyStream(encoder.embed(X), y)
    fast = prequential_evaluation(embedded, NaiveBayes(embedded.get_schema()))
    assert fast.cumulative.accuracy() == pytest.approx(accuracy, abs=0.5)

    # Save and restore: same predictions, and it keeps learning.
    path = tmp_path / "learner.pkl"
    learner.save(path)
    restored = OnlineTransferLearner.load(path)
    assert restored.encoder.info["backend"] == encoder.info["backend"]
    stream.restart()
    for instance in list(stream)[:50]:
        assert restored.predict(instance) == learner.predict(instance)
        restored.train(instance)


def test_online_transfer_regressor(encoder):
    X, y = windows(300)
    target = X[:, -1] / X.mean(axis=1) + y  # depends on the shape of the window
    stream = NumpyStream(X, target, target_type="numeric")
    learner = OnlineTransferLearner(stream.get_schema(), encoder, FIMTDD)
    result = prequential_evaluation(stream, learner)
    assert np.isfinite(result.cumulative.rmse())


def test_each_instance_is_embedded_once(encoder, monkeypatch):
    X, y = windows(30)
    stream = NumpyStream(X, y)
    learner = OnlineTransferLearner(stream.get_schema(), encoder, NaiveBayes)
    calls = []
    real = encoder.embed
    monkeypatch.setattr(encoder, "embed", lambda x: calls.append(1) or real(x))
    prequential_evaluation(stream, learner)
    assert len(calls) == 30


@pytest.mark.skipif(not os.environ.get("FUGAXML_NETWORK_TESTS"), reason="downloads 33 MB; set FUGAXML_NETWORK_TESTS=1")
@pytest.mark.parametrize("backend", BACKENDS)
def test_pretrained_chronos_t5_tiny(backend):
    model = FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend=backend)
    assert model.info["license"] == "Apache-2.0" and model.info["n_parameters"] == 8394496
    ref = json.load(open(os.path.join(FIXTURES, "chronos-t5-tiny.json")))
    np.testing.assert_allclose(model.embed(ref["series"]), ref["pooled_embedding"], atol=1e-4)
    median = np.median(model.forecast(50.0 + np.arange(100), 12, seed=1), axis=0)
    assert 140 < median[0] < median[-1] < 175
