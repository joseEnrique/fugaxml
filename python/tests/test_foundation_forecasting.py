"""Online forecasting: adaptation on observed values only, rolling-origin
evaluation, several variables, covariates, missing values and series of
different lengths. On the tiny fixture models; needs the PyTorch backend."""
import os

import numpy as np
import pytest

pytest.importorskip("chronos", reason="needs chronos-forecasting (pip install 'fugaxml[foundation]')")
import torch  # noqa: E402

from fugaxml.foundation import FoundationModel, LoRA, OnlineForecaster, rolling_origin_evaluation  # noqa: E402
from fugaxml.foundation.forecasting import ADAPTABLE  # noqa: E402

from test_foundation import FIXTURES, TINY  # noqa: E402

FAMILIES = {"chronos-bolt": "tiny-chronos-bolt", "chronos-2": "tiny-chronos-2", "chronos-3": "tiny-chronos-3"}


def load(kind):
    return FoundationModel.from_pretrained(os.path.join(FIXTURES, FAMILIES[kind]), backend="torch")


def series(n=400, seed=0):
    t = np.arange(n)
    return 10 + 3 * np.sin(t / 5) + np.random.default_rng(seed).normal(0, 0.1, n)


@pytest.mark.parametrize("kind", sorted(FAMILIES))
def test_adapting_lowers_the_models_own_loss_and_uses_observed_values_only(kind):
    assert kind in ADAPTABLE
    values = series()
    torch.manual_seed(0)
    forecaster = OnlineForecaster(load(kind), prediction_length=8, context_length=64, adapter=LoRA(rank=2), learning_rate=1e-2, update_every=4)
    assert forecaster.telemetry["updates"] == 0
    for v in values[:39]:
        forecaster.update(v)
    assert forecaster.telemetry["updates"] == 0, "no pair of (32 values of context, 8 of target) exists before 40 values"
    for v in values[39:200]:
        forecaster.update(v)
    first = forecaster.telemetry["last_loss"]
    pair = (values[100:164], values[164:172])
    with torch.no_grad():
        before = float(forecaster._loss([pair]))
    for v in values[200:]:
        forecaster.update(v)
    with torch.no_grad():
        after = float(forecaster._loss([pair]))
    assert forecaster.telemetry["updates"] == (400 - 40) // 4 + 1 and np.isfinite(first)
    assert after < before, "training on the stream lowers the loss on a window of it"
    assert forecaster.forecast().shape == (3, 8)

    # The forecast at a point does not depend on anything after it.
    def forecast_at_250(tail):
        torch.manual_seed(0)
        f = OnlineForecaster(load(kind), prediction_length=8, context_length=64, adapter=LoRA(rank=2), learning_rate=1e-2, update_every=4)
        for v in np.concatenate([values[:250], tail])[:250]:
            f.update(v)
        return f.forecast()

    assert np.array_equal(forecast_at_250(values[250:]), forecast_at_250(values[250:] * 100))


def test_frozen_forecaster_and_refusals():
    values = series(120)
    frozen = OnlineForecaster(load("chronos-bolt"), prediction_length=8, context_length=64)
    with pytest.raises(ValueError, match="no observed value"):
        frozen.forecast()
    for v in values:
        frozen.update(v)
    model = load("chronos-bolt")
    assert np.array_equal(frozen.forecast(), model.forecast_quantiles(values[-64:], 8)), "frozen: exactly the model on the newest values"
    assert frozen.telemetry["updates"] == 0 and len(frozen._history) == 72, "memory is bounded by context_length + prediction_length"
    with pytest.raises(ValueError, match="chronos-t5"):
        OnlineForecaster(FoundationModel.from_pretrained(TINY, backend="torch"), 8, adapter=LoRA(rank=2))
    with pytest.raises(ValueError, match="PyTorch"):
        OnlineForecaster(FoundationModel.from_pretrained(TINY, backend="candle"), 8, adapter=LoRA(rank=2))
    with pytest.raises(ValueError, match="prediction_length"):
        OnlineForecaster(model, 0)
    t5 = OnlineForecaster(FoundationModel.from_pretrained(TINY, backend="candle"), 4, context_length=32)
    for v in values:
        t5.update(v)
    assert t5.forecast().shape == (3, 4), "a frozen forecaster works with any forecasting model and backend"


def test_rolling_origin_gives_each_forecast_only_the_past():
    values = series(200)

    class Spy:
        prediction_length, quantile_levels = 10, (0.1, 0.5, 0.9)

        def __init__(self):
            self.seen, self.at_forecast = [], []

        def update(self, value):
            self.seen.append(value)

        def forecast(self):
            self.at_forecast.append(len(self.seen))
            return np.tile(self.seen[-1], (3, 10))  # naive: the last value

    spy = Spy()
    result = rolling_origin_evaluation(spy, values, start=50, step=25)
    assert result["origins"] == [50, 75, 100, 125, 150, 175] == spy.at_forecast, "at origin t exactly the t values before it were given"
    assert spy.seen == values[:175].tolist()
    assert np.isclose(result["mae"][0], np.abs(values[49] - values[50:60]).mean())
    assert result["mase"] > 0 and result["wql"] > 0 and result["protocol"] == "rolling origin, step 25, horizon 10"
    with pytest.raises(ValueError):
        rolling_origin_evaluation(Spy(), values, start=195)


# -- several variables and covariates --------------------------------------------------
@pytest.mark.parametrize("kind", ["chronos-2", "chronos-3"])
def test_several_variables_and_covariates(kind):
    model = load(kind)
    t = np.arange(96.0)
    a, b = np.sin(t / 4), np.cos(t / 4) * 2 + 5
    alone = model.forecast_quantiles(a, 8)
    joint = model.forecast_quantiles(np.stack([a, b]), 8)
    assert alone.shape == (3, 8) and joint.shape == (2, 3, 8)
    assert not np.allclose(joint[0], alone), "the variables are modelled together, not as two independent series"
    known = {"day": t % 7}
    with_past = model.forecast_quantiles(a, 8, past_covariates={"day": t % 7, "other": b})
    with_future = model.forecast_quantiles(a, 8, past_covariates={"day": t % 7, "other": b}, future_covariates={"day": (96 + np.arange(8)) % 7})
    assert with_past.shape == with_future.shape == (3, 8)
    assert not np.allclose(with_past, alone) and not np.allclose(with_future, with_past)
    assert np.array_equal(model.forecast_quantiles(a, 8), alone), "the univariate call is unchanged"
    for bad in (dict(past_covariates={"day": t[:50]}), dict(past_covariates=known, future_covariates={"day": t[:3]}),
                dict(past_covariates=known, future_covariates={"unknown": t[:8]}), dict(future_covariates={"day": t[:8]})):
        with pytest.raises(ValueError, match="covariate"):
            model.forecast_quantiles(a, 8, **bad)


def test_models_without_joint_modelling_refuse_it():
    t = np.arange(64.0)
    for model in (load("chronos-bolt"), FoundationModel.from_pretrained(TINY, backend="candle")):
        with pytest.raises(ValueError, match="Chronos-2 or Chronos-3"):
            model.forecast_quantiles(np.stack([t, t]), 4)
        with pytest.raises(ValueError, match="Chronos-2 or Chronos-3"):
            model.forecast_quantiles(t, 4, past_covariates={"a": t})
    with pytest.raises(ValueError):
        FoundationModel.from_pretrained(TINY, backend="candle").forecast(np.where(t == 3, np.nan, t), 4)


# -- missing values and lengths --------------------------------------------------------
@pytest.mark.parametrize("fixture", ["tiny-chronos", "tiny-chronos-bolt", "tiny-chronos-2", "tiny-chronos-3"])
def test_missing_values_in_forecasts(fixture):
    model = FoundationModel.from_pretrained(os.path.join(FIXTURES, fixture), backend="torch")
    values = series(96)
    gaps = values.copy()
    gaps[:3] = gaps[40:44] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        model.forecast_quantiles(gaps, 4)                       # the behaviour there was before
    masked = model.forecast_quantiles(gaps, 4, missing="mask")
    filled = model.forecast_quantiles(gaps, 4, missing="ffill")
    by_hand = values[3:].copy()
    by_hand[37:41] = values[39]
    assert np.isfinite(masked).all() and np.array_equal(filled, model.forecast_quantiles(by_hand, 4)), "ffill is the last observed value, the start cut"
    for how in ("mask", "ffill"):
        with pytest.raises(ValueError, match="no observed value"):
            model.forecast_quantiles(np.full(96, np.nan), 4, missing=how)
    with pytest.raises(ValueError, match="infinite"):
        model.forecast_quantiles(np.where(np.arange(96) == 5, np.inf, values), 4, missing="mask")
    with pytest.raises(ValueError, match="missing must be"):
        model.forecast_quantiles(values, 4, missing="zero")


def test_candle_backend_has_no_mask():
    model = FoundationModel.from_pretrained(TINY, backend="candle")
    gaps = series(64)
    gaps[10] = np.nan
    with pytest.raises(ValueError, match="ffill"):
        model.forecast_quantiles(gaps, 4, missing="mask")
    assert model.forecast_quantiles(gaps, 4, missing="ffill").shape == (3, 4)


@pytest.mark.parametrize("fixture", ["tiny-chronos", "tiny-chronos-bolt", "tiny-chronos-2", "tiny-chronos-3"])
def test_embedding_rows_of_different_lengths_and_with_gaps(fixture):
    model = FoundationModel.from_pretrained(os.path.join(FIXTURES, fixture), backend="torch")
    rows = [series(48, 1), series(64, 2), series(48, 3), series(30, 4)]
    together = model.embed(rows)
    assert together.shape == (4, model.embedding_dim)
    for row, embedded in zip(rows, together):
        assert np.allclose(embedded, model.embed(row), atol=1e-5), "no padding: each row is as embedded alone"
    gaps = rows[1].copy()
    gaps[:4] = gaps[20:23] = np.nan
    by_hand = rows[1][4:].copy()
    by_hand[16:19] = rows[1][19]
    with pytest.raises(ValueError, match="NaN"):
        model.embed(gaps)
    with pytest.raises(ValueError, match="NaN"):
        model.embed(np.stack([gaps, gaps]))
    assert np.allclose(model.embed(gaps, missing="ffill"), model.embed(by_hand), atol=1e-5)
    assert np.allclose(model.embed([rows[0], gaps], missing="ffill")[1], model.embed(by_hand), atol=1e-5)
    with pytest.raises(ValueError, match="no observed value"):
        model.embed([rows[0], np.full(48, np.nan)], missing="ffill")
    with pytest.raises(ValueError, match="missing must be"):
        model.embed(gaps, missing="zero")


# -- models of other libraries ---------------------------------------------------------
class Naive(torch.nn.Module):
    """A custom model with a forecast: the last value, spread by the level."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(1, 6)

    def forward(self, x):
        return self.proj(x.unsqueeze(-1))

    def forecast(self, context, prediction_length, quantile_levels):
        assert context.ndim == 1 and context.dtype == torch.float32 and not torch.is_grad_enabled()
        return torch.stack([context[-1] + (q - 0.5) for q in quantile_levels]).unsqueeze(1).repeat(1, prediction_length)


def test_forecast_contract_of_a_custom_model():
    net = Naive()
    plain = FoundationModel.from_torch(net, net, embedding_dim=6)
    assert plain.capabilities == ["embedding", "adaptation"]
    with pytest.raises(ValueError, match="no forecasting"):
        plain.forecast_quantiles(np.arange(10.0), 3)
    model = FoundationModel.from_torch(net, net, embedding_dim=6, forecast=net.forecast)
    assert model.capabilities == ["embedding", "forecasting", "adaptation"]
    quantiles = model.forecast_quantiles(np.arange(10.0), 3)
    assert quantiles.shape == (3, 3) and np.allclose(quantiles[:, 0], [8.6, 9.0, 9.4])
    gaps = np.arange(10.0)
    gaps[9] = np.nan
    assert np.allclose(model.forecast_quantiles(gaps, 3, missing="ffill")[1], 8.0)
    with pytest.raises(ValueError, match="ffill"):
        model.forecast_quantiles(gaps, 3, missing="mask")  # a custom model is never handed NaN
    forecaster = OnlineForecaster(model, prediction_length=3)
    result = rolling_origin_evaluation(forecaster, series(80), start=20)
    assert len(result["origins"]) == 20 and result["mase"] > 0
    with pytest.raises(ValueError, match="chronos"):
        OnlineForecaster(model, 3, adapter=LoRA(rank=2))
    with pytest.raises(ValueError, match="forecast_loss needs forecast"):
        FoundationModel.from_torch(net, net, embedding_dim=6, forecast_loss=lambda c, t: 0)

    # with its own loss, a custom model is adapted too
    class Trend(torch.nn.Module):
        """Forecasts the last value plus a learned step per horizon."""

        def __init__(self):
            super().__init__()
            self.proj, self.step = torch.nn.Linear(1, 6), torch.nn.Linear(1, 3, bias=False)

        def paths(self, context):
            return context[-1] + self.step(torch.ones(1, device=context.device))

        def forecast(self, context, prediction_length, quantile_levels):
            return self.paths(context)[:prediction_length].unsqueeze(0).repeat(len(quantile_levels), 1)

        def loss(self, contexts, targets):
            assert all(c.ndim == 1 for c in contexts) and targets.shape == (len(contexts), 3) and torch.is_grad_enabled()
            return ((torch.stack([self.paths(c) for c in contexts]) - targets) ** 2).mean()

    trend = Trend()
    with torch.no_grad():
        trend.step.weight.zero_()
    ramp = FoundationModel.from_torch(trend, lambda x: trend.proj(x.unsqueeze(-1)), embedding_dim=6, forecast=trend.forecast, forecast_loss=trend.loss)
    assert ramp.capabilities == ["embedding", "forecasting", "adaptation", "forecast_adaptation"]
    forecaster = OnlineForecaster(ramp, 3, context_length=16, adapter=LoRA(rank=1, target_modules=("step",)), learning_rate=0.05, update_every=1, min_context=4)
    line = 2.0 * np.arange(400)  # each step adds 2: the forecast should become last + 2, + 4, + 6
    before = np.abs(forecaster.model.forecast_quantiles(line[:20], 3)[1] - line[20:23]).mean()
    for v in line[:300]:
        forecaster.update(v)
    after = np.abs(forecaster.forecast()[1] - line[300:303]).mean()
    assert forecaster.telemetry["updates"] > 200 and after < before / 4, (before, after)
    forecaster.update(np.nan)  # a pair with a missing value is not given to a custom loss: the step uses the stored pairs
    assert np.isfinite(forecaster.telemetry["last_loss"]) and forecaster.telemetry["skipped_updates"] == 0
    wrong = FoundationModel.from_torch(net, net, embedding_dim=6, forecast=lambda c, h, q: torch.zeros(h))
    with pytest.raises(ValueError, match="expected"):
        wrong.forecast_quantiles(np.arange(10.0), 3)
    assert "forecast_adaptation" in load("chronos-bolt").capabilities
    assert "forecast_adaptation" not in FoundationModel.from_pretrained(TINY, backend="torch").capabilities


@pytest.mark.skipif(not os.environ.get("FUGAXML_NETWORK_TESTS"), reason="downloads TimesFM (0.9 GB) and MOMENT; set FUGAXML_NETWORK_TESTS=1")
def test_loaders_of_timesfm_and_moment(tmp_path):
    import pickle

    from fugaxml.foundation import OnlineAdapterLearner, load_moment, load_timesfm
    from fugaxml.foundation.loaders import PINNED
    from fugaxml.stream import NumpyStream

    from test_foundation import windows

    device = os.environ.get("FUGAXML_TEST_DEVICE", "cpu")
    X, y = windows(96)
    values = series(300)
    timesfm = load_timesfm(device=device)
    assert timesfm.capabilities == ["embedding", "forecasting", "adaptation", "forecast_adaptation"]
    assert timesfm.info["revision"] == PINNED[timesfm.info["id"]][0] and timesfm.info["architecture"] == "timesfm-2.5" and timesfm.info["license"] == "Apache-2.0"
    assert timesfm.embed(X[:4]).shape == (4, 1280)
    quantiles = timesfm.forecast_quantiles(values[:256], 24, (0.1, 0.25, 0.5, 0.9))
    assert quantiles.shape == (4, 24) and (np.diff(quantiles, axis=0) >= -1e-4).all(), "levels in order; 0.25 is interpolated"
    assert np.abs(quantiles[2] - values[256:280]).mean() < np.abs(values[255] - values[256:280]).mean(), "better than repeating the last value"
    with pytest.raises(ValueError, match="at most 128"):
        timesfm.forecast_quantiles(values, 200)
    assert rolling_origin_evaluation(OnlineForecaster(timesfm, 24, context_length=256), values, start=200)["mase"] > 0

    # its forecasts can be trained online, on its own loss, and resumed from a checkpoint
    adapting = OnlineForecaster(load_timesfm(device=device), 24, context_length=256, adapter=LoRA(rank=2, target_modules=("q_proj", "v_proj")),
                                learning_rate=1e-4, update_every=8, batch_size=2)  # small steps: two copies of the model are loaded here
    for v in values[:200]:
        adapting.update(v)
    assert adapting.telemetry["updates"] > 10 and np.isfinite(adapting.telemetry["last_loss"])
    assert any(float(t.abs().sum()) > 0 for name, t in adapting.adapter_state().items() if name.endswith(".b")), "the adapters moved"
    adapting.save_checkpoint(tmp_path / "timesfm.ckpt")
    resumed = OnlineForecaster.from_checkpoint(tmp_path / "timesfm.ckpt")
    assert np.allclose(resumed.forecast(), adapting.forecast(), atol=1e-4)
    del adapting, resumed

    moment = load_moment(device=device)
    assert moment.capabilities == ["embedding", "adaptation"] and moment.info["architecture"] == "moment" and moment.info["license"] == "MIT"
    assert moment.embed(X[:4]).shape == (4, moment.embedding_dim)
    with pytest.raises(ValueError, match="no forecasting"):
        moment.forecast_quantiles(values, 8)

    for model, adapter in ((timesfm, LoRA(rank=2, target_modules=("q_proj", "v_proj"))), (moment, LoRA(rank=2))):
        before = model.embed(X[:4])
        again = pickle.loads(pickle.dumps(model))  # stored as where it came from, not as weights
        assert again.info["revision"] == model.info["revision"] and np.allclose(again.embed(X[:4]), before, atol=1e-5)
        del again
        stream = NumpyStream(X, y)
        learner = OnlineAdapterLearner(stream.get_schema(), model, adapter=adapter, update_every=16)
        for instance in stream:
            learner.train(instance)
        assert learner.telemetry["updates"] == 6
        learner.save_checkpoint(tmp_path / "learner.pt")
        resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "learner.pt")  # rebuilds the base model from id and revision
        instance = next(iter(NumpyStream(X, y)))
        assert np.allclose(resumed.predict_proba(instance), learner.predict_proba(instance), atol=1e-5)


@pytest.mark.skipif(not os.environ.get("FUGAXML_NETWORK_TESTS"), reason="downloads four text encoders (700 MB); set FUGAXML_NETWORK_TESTS=1")
@pytest.mark.parametrize("model_id, license", [("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "Apache-2.0"),
                                                ("BAAI/bge-small-en-v1.5", "MIT"), ("intfloat/e5-small-v2", "MIT")])
def test_other_text_encoders(model_id, license):
    from fugaxml.foundation import load_text_encoder

    model = load_text_encoder(model_id, device=os.environ.get("FUGAXML_TEST_DEVICE", "cpu"))
    assert model.info["license"] == license and model.info["pooling"] == ("cls" if "bge" in model_id else "mean")
    texts = ["the cat sat on the mat", "a kitten rests on a rug", "interest rates rose again this quarter", "the central bank raised rates"]
    if "multilingual" in model_id:
        texts[1], texts[3] = "un gatito descansa sobre una alfombra", "el banco central subió los tipos de interés"
    X = model.tokenize(texts, max_length=32)
    E = model.embed(X)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    assert E.shape == (4, 384) and E[0] @ E[1] > E[0] @ E[2] and E[2] @ E[3] > E[1] @ E[3], "texts on the same subject are closer"
    assert np.allclose(model.embed(model.tokenize(texts[:1], max_length=64)), model.embed(X[:1]), atol=1e-4), "padding does not change an embedding"


@pytest.mark.skipif(not os.environ.get("FUGAXML_NETWORK_TESTS"), reason="downloads a text encoder (90 MB); set FUGAXML_NETWORK_TESTS=1")
def test_long_texts_in_pieces(tmp_path):
    import pickle

    from fugaxml.foundation import OnlineAdapterLearner, load_text_encoder
    from fugaxml.stream import NumpyStream

    device = os.environ.get("FUGAXML_TEST_DEVICE", "cpu")
    one, four = load_text_encoder(device=device), load_text_encoder(device=device, chunks=4)
    animals, money = "the dog barked at the cat while a horse ran across the field ", "the bank raised its interest rate and the stock market fell "
    short, long = "the cat sat on the mat", animals * 3 + money * 12
    X = four.tokenize([short, long], max_length=16)
    assert X.shape == (2, 64) and (X[0, 16:] == 0).all() and (X[1].reshape(4, 16) != 0).all(), "a short text fills one piece, a long one all four"
    assert np.allclose(four.embed(X[:1]), one.embed(one.tokenize([short], 16)), atol=1e-5), "a text that fits is embedded as before"
    assert np.allclose(four.embed(X), np.vstack([four.embed(X[:1]), four.embed(X[1:])]), atol=1e-5), "a text does not depend on its batch"

    def cosine(a, b):
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    about_money, cut, whole = one.embed(one.tokenize([money], 16))[0], one.embed(one.tokenize([long], 16))[0], four.embed(X[1:])[0]
    assert cosine(whole, about_money) > cosine(cut, about_money) + 0.1, "what comes after the first piece is read"
    again = pickle.loads(pickle.dumps(four))
    assert again.info["chunks"] == 4 and np.allclose(again.embed(again.tokenize([short, long], 16)), four.embed(X), atol=1e-5)
    with pytest.raises(ValueError, match="cannot be split into 4 pieces"):
        four.embed(X[:, :30])
    with pytest.raises(ValueError, match="chunks must be at least 1"):
        load_text_encoder(chunks=0)

    # The class is in the end of the text, past the first piece.
    texts = [animals * 2 + (animals if label else money) for label in (0, 1)] * 24
    X, y = four.tokenize(texts, 16), np.array([0, 1] * 24)
    stream = NumpyStream(X, y)
    learner = OnlineAdapterLearner(stream.get_schema(), four, adapter=LoRA(rank=2, target_modules=("query", "value")), update_every=8)
    hits = []
    for instance in stream:
        hits.append(learner.predict(instance) == instance.y_index)
        learner.train(instance)
    assert learner.telemetry["updates"] == 6 and np.mean(hits[24:]) > 0.9
    learner.save_checkpoint(tmp_path / "long.pt")
    resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "long.pt")
    assert np.allclose(resumed.predict_proba(next(iter(NumpyStream(X, y)))), learner.predict_proba(next(iter(NumpyStream(X, y)))), atol=1e-5)


@pytest.mark.skipif(not os.environ.get("FUGAXML_NETWORK_TESTS"), reason="downloads a text encoder (90 MB); set FUGAXML_NETWORK_TESTS=1")
def test_loader_of_a_text_encoder(tmp_path):
    import pickle

    from fugaxml.foundation import OnlineAdapterLearner, load_text_encoder
    from fugaxml.stream import NumpyStream

    device = os.environ.get("FUGAXML_TEST_DEVICE", "cpu")
    model = load_text_encoder(device=device)
    assert model.capabilities == ["embedding", "adaptation"] and model.info["architecture"] == "text-encoder" and model.info["license"] == "Apache-2.0"
    texts = ["the cat sat on the mat", "a kitten rests on a rug", "interest rates rose again this quarter", "the central bank raised rates"]
    X = model.tokenize(texts, max_length=32)
    assert X.shape == (4, 32) and X[0, -1] == 0, "padded to a fixed length"
    E = model.embed(X)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    assert E.shape == (4, 384) and E[0] @ E[1] > E[0] @ E[2] and E[2] @ E[3] > E[1] @ E[3], "texts on the same subject are closer"
    assert np.allclose(model.embed(model.tokenize(texts[:1], max_length=64)), model.embed(X[:1]), atol=1e-4), "padding does not change an embedding"
    again = pickle.loads(pickle.dumps(model))
    assert np.allclose(again.embed(again.tokenize(texts, 32)), model.embed(X), atol=1e-5)
    del again

    animals = ["the dog barked at the cat", "a horse and a cow in the field", "birds sing in the tree", "the fish swims in the pond"]
    money = ["the bank raised its interest rate", "stocks fell on the market today", "the company reported a profit", "investors bought more bonds"]
    X, y = model.tokenize((animals + money) * 12, 16), np.array(([0] * 4 + [1] * 4) * 12)
    stream = NumpyStream(X, y)
    learner = OnlineAdapterLearner(stream.get_schema(), model, adapter=LoRA(rank=2, target_modules=("query", "value")), update_every=8)
    hits = []
    for instance in stream:
        hits.append(learner.predict(instance) == instance.y_index)
        learner.train(instance)
    assert learner.telemetry["updates"] == 12 and np.mean(hits[48:]) > 0.9
    learner.save_checkpoint(tmp_path / "text.pt")
    resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "text.pt")
    instance = next(iter(NumpyStream(X, y)))
    assert np.allclose(resumed.predict_proba(instance), learner.predict_proba(instance), atol=1e-5)


# -- several variables and covariates when adapting; checkpoints ---------------------------
def joint_data(n=260, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    driver = np.sin(t / 7) + rng.normal(0, 0.05, n)
    target = np.stack([10 + 3 * driver + rng.normal(0, 0.1, n), 5 - 2 * driver + rng.normal(0, 0.1, n)])
    return target, {"driver": driver, "hour": (t % 24).astype(float)}


@pytest.mark.parametrize("kind", ["chronos-2", "chronos-3"])
def test_forecaster_with_several_variables_and_covariates_adapts_and_never_reads_ahead(kind):
    target, covariates = joint_data()
    make = lambda: OnlineForecaster(load(kind), prediction_length=8, context_length=64, adapter=LoRA(rank=2), learning_rate=1e-2,  # noqa: E731
                                    update_every=4, variates=2, past_covariates=["driver"], future_covariates=["hour"])
    forecaster = make()
    seen = []
    loss = forecaster._loss

    def recording(batch):
        seen.append([(c.copy(), t.copy()) for c, t in batch])
        return loss(batch)

    forecaster._loss = recording
    for t in range(120):
        forecaster.update(target[:, t], {name: values[t] for name, values in covariates.items()})
    assert forecaster.telemetry["updates"] > 5 and np.isfinite(forecaster.telemetry["last_loss"])
    context, future = seen[-1][0]  # the newest pair: two variables, the driver, the hour
    assert context.shape[0] == 4 and future.shape == (4, 8)
    end = 120 - forecaster._since_step  # the pair was cut at the last step, `_since_step` values ago
    rows = np.stack([target[0], target[1], covariates["driver"], covariates["hour"]])
    assert np.array_equal(np.concatenate([context, future], axis=1), rows[:, end - context.shape[1] - 8:end]), "only steps already given"

    quantiles = forecaster.forecast({"hour": covariates["hour"][120:128]})
    assert quantiles.shape == (2, 3, 8) and np.isfinite(quantiles).all()
    other = forecaster.forecast({"hour": covariates["hour"][120:128] + 5})
    assert not np.allclose(quantiles, other), "the values known ahead reach the model"

    with pytest.raises(ValueError, match="one value of each covariate"):
        forecaster.update(target[:, 120])
    with pytest.raises(ValueError, match="needs the next 8 values"):
        forecaster.forecast()
    with pytest.raises(ValueError, match="unique"):
        OnlineForecaster(load(kind), 8, past_covariates=["a"], future_covariates=["a"])

    # the loss ignores the future of a past-only covariate: changing it changes nothing
    forecaster._loss = loss
    context, future = seen[-1][0]
    changed = future.copy()
    changed[2] += 100.0  # row 2 is the past-only covariate
    with torch.no_grad():
        assert float(loss([(context, future)])) == float(loss([(context, changed)]))
        moved = future.copy()
        moved[3] += 100.0  # row 3 is known ahead: it is an input
        assert float(loss([(context, future)])) != float(loss([(context, moved)]))


def test_bolt_refuses_several_variables_and_covariates():
    for options in (dict(variates=2), dict(past_covariates=["x"]), dict(future_covariates=["x"])):
        with pytest.raises(ValueError, match="Chronos-2 or Chronos-3"):
            OnlineForecaster(load("chronos-bolt"), 8, **options)


def test_rolling_origin_with_several_variables_and_covariates():
    target, covariates = joint_data()
    forecaster = OnlineForecaster(load("chronos-2"), prediction_length=8, context_length=64, variates=2, past_covariates=["driver"], future_covariates=["hour"])
    scores = rolling_origin_evaluation(forecaster, target, start=100, covariates=covariates)
    assert scores["origins"] == list(range(100, 253, 8)) and np.isfinite(scores["mase"]) and np.isfinite(scores["wql"])
    with pytest.raises(ValueError, match="one value per step"):
        rolling_origin_evaluation(forecaster, target, start=100, covariates={"driver": covariates["driver"][:50], "hour": covariates["hour"]})


@pytest.mark.parametrize("options", [dict(), dict(adapter=True), dict(adapter=True, variates=2, past_covariates=["driver"], future_covariates=["hour"])],
                         ids=["frozen", "adapted", "adapted, joint"])
def test_forecaster_checkpoint_resumes_exactly(tmp_path, options):
    target, covariates = joint_data()
    joint = "variates" in options

    def make():
        opts = {**options, "adapter": LoRA(rank=2, dropout=0.1) if options.get("adapter") else None}
        return OnlineForecaster(load("chronos-2"), prediction_length=8, context_length=64, learning_rate=1e-2, update_every=4, **opts)

    def feed(forecaster, start, stop):
        for t in range(start, stop):
            if joint:
                forecaster.update(target[:, t], {name: values[t] for name, values in covariates.items()})
            else:
                forecaster.update(target[0, t])

    ahead = {"hour": covariates["hour"][150:158]} if joint else None
    torch.manual_seed(3)
    whole = make()
    feed(whole, 0, 150)
    torch.manual_seed(3)
    first = make()
    feed(first, 0, 86)  # in the middle of the four values between two steps
    path = tmp_path / "forecaster.ckpt"
    first.save_checkpoint(path)
    torch.manual_seed(99)  # the checkpoint brings its own random state
    resumed = OnlineForecaster.from_checkpoint(path)
    feed(resumed, 86, 150)
    assert resumed.telemetry == whole.telemetry and resumed._seen == 150
    assert np.array_equal(resumed.forecast(ahead) if joint else resumed.forecast(), whole.forecast(ahead) if joint else whole.forecast())
    if options.get("adapter"):
        assert all(torch.equal(a, b) for a, b in zip(resumed.adapter_state().values(), whole.adapter_state().values()))
        assert whole.telemetry["updates"] > 10

    path.write_bytes(path.read_bytes()[:0] + b"junk")
    with pytest.raises(Exception):
        OnlineForecaster.from_checkpoint(path)


# -- masks of missing values in embeddings ---------------------------------------------------
ALL = {"chronos-t5": TINY, **{kind: os.path.join(FIXTURES, name) for kind, name in FAMILIES.items()}}


@pytest.mark.parametrize("kind", sorted(ALL))
def test_masked_embedding_leaves_missing_positions_out_of_the_pooling(kind):
    from chronos import BaseChronosPipeline  # noqa: F401

    model = FoundationModel.from_pretrained(ALL[kind], backend="torch")
    native = model.native
    patch = 1 if kind == "chronos-t5" else native.module.chronos_config.input_patch_size
    values = series(8 * patch if patch > 1 else 48)
    complete = model.embed(values)
    assert np.allclose(model.embed(values, missing="mask"), complete, atol=1e-6), "without NaN the mask changes nothing"

    # Missing values in front, in whole patches: the model masks them, so the embedding is that of the rest of the series alone.
    gap = 2 * patch if patch > 1 else 10
    holed = values.copy()
    holed[:gap] = np.nan
    masked = model.embed(holed, missing="mask")
    assert np.isfinite(masked).all()
    assert np.allclose(masked, model.embed(values[gap:]), atol=1e-4), np.abs(masked - model.embed(values[gap:])).max()

    # The plain mean over every position, masked ones included, is a different vector: that is the contamination avoided.
    with torch.no_grad():
        plain = native.states(torch.tensor(holed[None], dtype=torch.float32)).mean(dim=1)[0].double().cpu().numpy()
    assert not np.allclose(plain, masked, atol=1e-4)

    # Gaps inside the series, and rows of different lengths in one call.
    inside = values.copy()
    inside[5 * patch if patch > 1 else 20: (6 * patch if patch > 1 else 26)] = np.nan
    both = model.embed([holed, inside[: len(inside) - patch]], missing="mask")
    assert both.shape == (2, model.embedding_dim) and np.allclose(both[0], masked, atol=1e-6) and np.isfinite(both).all()
    assert not np.allclose(model.embed(inside, missing="mask"), complete, atol=1e-4)

    with pytest.raises(ValueError, match="no observed value"):
        model.embed(np.full(len(values), np.nan), missing="mask")
    with pytest.raises(ValueError):
        model.embed(holed)


def test_mask_is_refused_where_there_is_none():
    candle = FoundationModel.from_pretrained(TINY, backend="candle")
    with pytest.raises(ValueError, match="no handling of missing values"):
        candle.embed(np.array([1.0, np.nan, 2.0, 3.0]), missing="mask")
    net = torch.nn.Linear(16, 4)
    custom = FoundationModel.from_torch(net, lambda x: net(x), embedding_dim=4, name="custom")
    with pytest.raises(ValueError, match="no handling of missing values"):
        custom.embed(np.r_[np.nan, np.ones(15)], missing="mask")


def test_learners_with_masked_missing_values():
    from fugaxml.classifier import NaiveBayes
    from fugaxml.foundation import OnlineAdapterLearner, OnlineTransferLearner
    from fugaxml.stream import NumpyStream

    rng = np.random.default_rng(0)
    t = np.arange(48)
    y = rng.integers(0, 2, 200)
    X = np.where(y[:, None] == 1, np.sin(t / 3), (t % 12) / 6.0) * 5 + 10 + rng.normal(0, 0.2, (200, 48))
    X[rng.random(X.shape) < 0.15] = np.nan  # 15 % of the values are missing
    X[:, 0] = 10.0                          # and every row has an observed value
    for build in (lambda s: OnlineAdapterLearner(s, FoundationModel.from_pretrained(TINY, backend="torch"), adapter=LoRA(rank=2), update_every=8, missing="mask"),
                  lambda s: OnlineTransferLearner(s, FoundationModel.from_pretrained(TINY, backend="torch"), NaiveBayes, missing="mask")):
        stream = NumpyStream(X, y)
        learner, hits = build(stream.get_schema()), []
        for instance in stream:
            hits.append(learner.predict(instance) == instance.y_index)
            learner.train(instance)
        assert np.mean(hits[100:]) > 0.9, np.mean(hits[100:])
    stream = NumpyStream(X, y)
    strict = OnlineAdapterLearner(stream.get_schema(), FoundationModel.from_pretrained(TINY, backend="torch"))
    with pytest.raises(ValueError, match='missing="mask"'):
        strict.predict(next(iter(stream)) if not np.isnan(X[0]).any() else stream.next_instance())
    with pytest.raises(ValueError, match="missing must be"):
        OnlineAdapterLearner(stream.get_schema(), FoundationModel.from_pretrained(TINY, backend="torch"), missing="ffill")


# -- timestamps and irregular sampling -------------------------------------------------------
def test_forecaster_puts_irregular_observations_on_a_grid(tmp_path):
    values = series(120)
    regular = OnlineForecaster(load("chronos-bolt"), 8, context_length=64)
    for v in values[:100]:
        regular.update(v)
    timed = OnlineForecaster(load("chronos-bolt"), 8, context_length=64, frequency=10.0)
    for i, v in enumerate(values[:100]):
        timed.update(v, timestamp=1000.0 + 10 * i + (i % 3))         # jitter inside the step
    assert np.array_equal(timed.forecast(), regular.forecast()), "one observation per step: the same series"
    assert timed.forecast_timestamps()[:2] == [2000.0, 2010.0]

    # several in one step are averaged, a step with none is missing, and going back raises
    grid = OnlineForecaster(load("chronos-bolt"), 8, context_length=64, frequency=np.timedelta64(1, "h"))
    t0 = np.datetime64("2026-01-01T00:00")
    for minutes, v in [(0, 1.0), (20, 3.0), (70, 5.0), (200, 7.0)]:   # hours 0, 0, 1, 3: hour 2 has nothing
        grid.update(v, timestamp=t0 + np.timedelta64(minutes, "m"))
    assert np.allclose(np.concatenate(list(grid._history)), [2.0, 5.0, np.nan], equal_nan=True) and grid._open()[0] == 7.0
    assert grid.forecast().shape == (3, 8) and grid.forecast_timestamps()[0] == np.datetime64("2026-01-01T04:00")
    with pytest.raises(ValueError, match="before the step in progress"):
        grid.update(1.0, timestamp=t0 + np.timedelta64(150, "m"))
    with pytest.raises(ValueError, match="give both or neither"):
        grid.update(1.0)
    with pytest.raises(ValueError, match="give both or neither"):
        regular.update(1.0, timestamp=5.0)
    with pytest.raises(ValueError, match="positive"):
        OnlineForecaster(load("chronos-bolt"), 8, frequency=0.0)

    grid.save_checkpoint(tmp_path / "grid.ckpt")                      # the step in progress is saved too
    resumed = OnlineForecaster.from_checkpoint(tmp_path / "grid.ckpt")
    for forecaster in (grid, resumed):
        forecaster.update(9.0, timestamp=t0 + np.timedelta64(250, "m"))
    assert np.array_equal(resumed.forecast(), grid.forecast())

    # a model that takes no NaN gets the gaps forward-filled
    net = Naive()
    custom = OnlineForecaster(FoundationModel.from_torch(net, net, embedding_dim=6, forecast=net.forecast), 3, frequency=1.0)
    for t, v in [(0.0, 4.0), (1.0, 6.0), (5.2, 6.5)]:
        custom.update(v, timestamp=t)
    assert np.allclose(custom.forecast()[1], 6.5)
    custom.update(np.nan, timestamp=9.0)                              # the step in progress has no observed value: the last one before it
    assert np.allclose(custom.forecast()[1], 6.5)


def test_rolling_origin_with_timestamps():
    values = series(200)
    plain = rolling_origin_evaluation(OnlineForecaster(load("chronos-bolt"), 8, context_length=64), values, start=100)
    times = 50.0 + 2.0 * np.arange(200) + 0.3 * (np.arange(200) % 4)                 # one observation per step of 2, at jittered times
    timed = rolling_origin_evaluation(OnlineForecaster(load("chronos-bolt"), 8, context_length=64, frequency=2.0), values, start=100, timestamps=times)
    assert timed["origins"] == plain["origins"] and np.allclose(timed["mae"], plain["mae"]) and "grid of 2.0" in timed["protocol"]

    # causal with gaps: changing observations at or after an origin step does not change the forecast made there
    rng = np.random.default_rng(3)
    times = np.sort(rng.uniform(0, 400, 150))                                         # irregular: some steps of 2 are empty, some hold several
    times[0] = 0.0

    class Recording(OnlineForecaster):
        def forecast(self, *args):
            out = super().forecast(*args)
            self.made = getattr(self, "made", []) + [out]
            return out

    def run(obs):
        forecaster = Recording(load("chronos-bolt"), 8, context_length=64, frequency=2.0)
        return rolling_origin_evaluation(forecaster, obs, start=100, step=20, timestamps=times), forecaster.made

    obs = 10 + np.sin(times / 9)
    result, made = run(obs)
    changed = obs.copy()
    changed[times >= 2.0 * result["origins"][1]] += 5.0
    result2, made2 = run(changed)
    assert len(made) >= 3 and np.array_equal(made[0], made2[0]) and np.array_equal(made[1], made2[1]) and not np.array_equal(made[2], made2[2])
    assert result["mase"] > 0 and result["mae"][0] == result2["mae"][0]
    with pytest.raises(ValueError, match="frequency"):
        rolling_origin_evaluation(OnlineForecaster(load("chronos-bolt"), 8), obs, start=100, timestamps=times)
    with pytest.raises(ValueError, match="time order"):
        rolling_origin_evaluation(OnlineForecaster(load("chronos-bolt"), 8, frequency=2.0), obs, start=100, timestamps=times[::-1])


def test_a_silence_longer_than_the_context():
    """Observed on real sensor data: a day without readings empties the context."""
    times = np.r_[np.arange(0.0, 100.0), np.arange(300.0, 420.0)]          # nothing between 100 and 300
    values = 10 + np.sin(times / 5)
    forecaster = OnlineForecaster(load("chronos-bolt"), 8, context_length=32, frequency=1.0)
    assert not forecaster.ready
    for t, v in zip(times[:100], values[:100]):
        forecaster.update(v, timestamp=t)
    assert forecaster.ready
    forecaster._move(250)                                                  # time passes without readings
    assert not forecaster.ready
    with pytest.raises(ValueError, match="no observed value in the last 32 steps"):
        forecaster.forecast()
    forecaster.update(values[100], timestamp=times[100])
    assert forecaster.ready and forecaster.forecast().shape == (3, 8)

    scores = rolling_origin_evaluation(OnlineForecaster(load("chronos-bolt"), 8, context_length=32, frequency=1.0), values, start=40, step=20, timestamps=times)
    # Origins 40 to 400 by 20. From 140 to 300 the context is empty: skipped. At 100 and 120 there is a
    # context and a forecast, but no reading in the 8 steps that follow, so nothing to score.
    assert scores["skipped_origins"] == 9 and scores["origins"] == [40, 60, 80, 320, 340, 360, 380, 400], scores["origins"]
    plain = rolling_origin_evaluation(OnlineForecaster(load("chronos-bolt"), 8, context_length=32), values, start=40)
    assert plain["skipped_origins"] == 0


@pytest.mark.skipif(not os.environ.get("FUGAXML_NETWORK_TESTS"), reason="downloads Timestral-5M; set FUGAXML_NETWORK_TESTS=1")
def test_loader_of_timestral(tmp_path):
    import pickle

    pytest.importorskip("timestral")  # pip install git+https://github.com/mistralai/timestral.git
    from fugaxml.foundation import OnlineAdapterLearner, load_timestral
    from fugaxml.foundation.loaders import PINNED
    from fugaxml.stream import NumpyStream

    from test_foundation import windows

    device = os.environ.get("FUGAXML_TEST_DEVICE", "cpu")
    X, y = windows(96)
    values = series(300)
    model = load_timestral(device=device)
    assert model.capabilities == ["embedding", "forecasting", "adaptation"], "frozen forecasts: the package has no training loss"
    assert model.info["revision"] == PINNED["mistralai/Timestral-5M"][0] and model.info["architecture"] == "timestral" and model.info["license"] == "Modified MIT"
    assert model.embed(X[:4]).shape == (4, 192)
    assert np.allclose(model.embed(X[:2, :50]), model.embed(X[:2, :50] * 100 + 5), atol=1e-3), "a window that is not a multiple of the patch; scale does not matter"
    quantiles = model.forecast_quantiles(values[:256], 24, (0.1, 0.25, 0.5, 0.9))
    assert quantiles.shape == (4, 24) and (np.diff(quantiles, axis=0) >= -1e-4).all()
    assert np.abs(quantiles[2] - values[256:280]).mean() < np.abs(values[255] - values[256:280]).mean(), "better than repeating the last value"
    with pytest.raises(ValueError, match="quantile levels"):
        model.forecast_quantiles(values, 8, (0.001, 0.5))
    assert rolling_origin_evaluation(OnlineForecaster(model, 24, context_length=256), values, start=200)["mase"] > 0

    before = model.embed(X[:4])
    again = pickle.loads(pickle.dumps(model))
    assert again.info["revision"] == model.info["revision"] and np.allclose(again.embed(X[:4]), before, atol=1e-5)
    stream = NumpyStream(X, y)
    learner = OnlineAdapterLearner(stream.get_schema(), model, adapter=LoRA(rank=2, target_modules=("wQKV", "wO")), update_every=16)
    for instance in stream:
        learner.train(instance)
    assert learner.telemetry["updates"] == 6 and any(float(w.lora_b.abs().sum()) > 0 for w in learner._lora), "the adapters moved"
    learner.save_checkpoint(tmp_path / "timestral.ckpt")
    resumed = OnlineAdapterLearner.from_checkpoint(tmp_path / "timestral.ckpt")
    instance = next(iter(NumpyStream(X, y)))
    assert np.allclose(resumed.predict_proba(instance), learner.predict_proba(instance), atol=1e-5)
