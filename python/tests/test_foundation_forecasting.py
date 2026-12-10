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
        model.embed(gaps, missing="mask")
