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
TINY_BOLT = os.path.join(FIXTURES, "tiny-chronos-bolt")
# The torch-only families: fixture directory -> (architecture, parameters).
QUANTILE_MODELS = {"tiny-chronos-bolt": ("chronos-bolt", 15632), "tiny-chronos-2": ("chronos-2", 9784), "tiny-chronos-3": ("chronos-3", 78890)}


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
    assert encoder.capabilities == ["embedding", "forecasting"] + (["adaptation"] if info["backend"] == "torch" else []) and encoder.embedding_dim == 16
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


def test_forecast_quantiles_from_sample_paths(encoder):
    series = np.sin(np.arange(60) / 5) + 2
    q = encoder.forecast_quantiles(series, 8, quantile_levels=[0.1, 0.5, 0.9], num_samples=9, seed=3)
    assert q.shape == (3, 8) and (np.diff(q, axis=0) >= 0).all()
    np.testing.assert_allclose(q[1], np.median(encoder.forecast(series, 8, 9, seed=3), axis=0))
    with pytest.raises(ValueError, match="between 0 and 1"):
        encoder.forecast_quantiles(series, 8, quantile_levels=[1.5])


@pytest.mark.skipif(not HAS_TORCH, reason="needs chronos-forecasting")
@pytest.mark.parametrize("fixture", QUANTILE_MODELS)
def test_quantile_models(fixture, tmp_path):
    import torch

    architecture, parameters = QUANTILE_MODELS[fixture]
    bolt = FoundationModel.from_pretrained(os.path.join(FIXTURES, fixture))
    info = bolt.info
    assert (info["architecture"], info["backend"], info["embedding_dim"]) == (architecture, "torch", 16)
    assert (info["context_length"], info["prediction_length"], info["n_parameters"]) == (48, 8, parameters)

    X, y = windows(300)
    batch = bolt.embed(X)
    assert batch.shape == (300, 16) and np.isfinite(batch).all()
    np.testing.assert_allclose(batch[:10], np.stack([bolt.embed(row) for row in X[:10]]), atol=1e-5)
    np.testing.assert_allclose(bolt.embed(np.arange(100.0)), bolt.embed(np.arange(52.0, 100.0)), atol=1e-5, err_msg="only the last 48 values are read")
    official = bolt.native._pipe.embed([torch.tensor(row, dtype=torch.float32) for row in X[:10]])[0]
    official = np.stack([e.reshape(-1, 16).mean(0).double().numpy() for e in official])
    np.testing.assert_allclose(batch[:10], official, atol=1e-5, err_msg="the mean of what the official embed returns")

    q = bolt.forecast_quantiles(X[0], 8, quantile_levels=[0.1, 0.5, 0.9])
    assert q.shape == (3, 8) and np.isfinite(q).all()  # random weights: the quantiles may cross
    np.testing.assert_array_equal(q, bolt.forecast_quantiles(X[0], 8, quantile_levels=[0.1, 0.5, 0.9]))
    with pytest.raises(ValueError, match="forecast_quantiles"):
        bolt.forecast(X[0], 8)
    with pytest.raises(ValueError, match="quantile levels"):
        bolt.forecast_quantiles(X[0], 8, quantile_levels=[0.05])
    with pytest.raises(ValueError, match="between 1 and 8"):
        bolt.forecast_quantiles(X[0], 9)
    with pytest.raises(ValueError, match="row 0"):
        bolt.forecast_quantiles(np.array([1.0, np.nan]), 4)
    with pytest.raises(ValueError, match="no supported architecture"):
        FoundationModel.from_pretrained(os.path.join(FIXTURES, fixture), backend="candle")

    stream = NumpyStream(X, y)
    learner = OnlineTransferLearner(stream.get_schema(), bolt, NaiveBayes)
    assert prequential_evaluation(stream, learner).cumulative.accuracy() > 75
    learner.save(tmp_path / "learner.pkl")
    restored = OnlineTransferLearner.load(tmp_path / "learner.pkl")
    assert restored.encoder.info["architecture"] == architecture
    stream.restart()
    assert all(restored.predict(i) == learner.predict(i) for i in list(stream)[:30])


# Every pinned model: id -> parameters. Downloads about 1.6 GB in all.
PRETRAINED = {
    "amazon/chronos-t5-mini": 20456192, "amazon/chronos-t5-small": 46154240,
    "amazon/chronos-bolt-tiny": 8652672, "amazon/chronos-bolt-mini": 21236096, "amazon/chronos-bolt-small": 47718016,
    "autogluon/chronos-2-small": 27934624, "amazon/chronos-2": 119477664,
    "amazon/chronos-3-tiny": 24742254, "amazon/chronos-3-mini": 46430990, "amazon/chronos-3-small": 155645134,
}


@pytest.mark.skipif(not (HAS_TORCH and os.environ.get("FUGAXML_NETWORK_TESTS")), reason="downloads the model; set FUGAXML_NETWORK_TESTS=1")
@pytest.mark.parametrize("model_id", PRETRAINED)
def test_pretrained_models(model_id):
    from fugaxml.foundation import _PINNED

    model = FoundationModel.from_pretrained(model_id, backend="torch")
    assert model.info["license"] == "Apache-2.0" and model.info["revision"] == _PINNED[model_id][0]
    assert model.info["n_parameters"] == PRETRAINED[model_id]
    low, median, high = model.forecast_quantiles(50.0 + np.arange(100), 12)
    assert 140 < median[0] < median[-1] < 175 and (low <= median).all() and (median <= high).all()
    X, _ = windows(8, width=64)
    embedding = model.embed(X)
    assert embedding.shape == (8, model.embedding_dim) and np.isfinite(embedding).all()
    if model.info["architecture"] == "chronos-t5":  # the Rust backend against PyTorch
        candle = FoundationModel.from_pretrained(model_id, backend="candle")
        assert candle.info["sha256"] and candle.info["n_parameters"] == PRETRAINED[model_id]
        np.testing.assert_allclose(candle.embed(X), embedding, atol=1e-4)


@pytest.mark.skipif(not os.environ.get("FUGAXML_NETWORK_TESTS"), reason="downloads 33 MB; set FUGAXML_NETWORK_TESTS=1")
@pytest.mark.parametrize("backend", BACKENDS)
def test_pretrained_chronos_t5_tiny(backend):
    model = FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend=backend)
    assert model.info["license"] == "Apache-2.0" and model.info["n_parameters"] == 8394496
    ref = json.load(open(os.path.join(FIXTURES, "chronos-t5-tiny.json")))
    np.testing.assert_allclose(model.embed(ref["series"]), ref["pooled_embedding"], atol=1e-4)
    median = np.median(model.forecast(50.0 + np.arange(100), 12, seed=1), axis=0)
    assert 140 < median[0] < median[-1] < 175
