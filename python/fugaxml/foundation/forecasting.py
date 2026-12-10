"""Forecasting a series as it arrives, with a pretrained forecaster that can
adapt to it (docs/foundation-forecasting.md).

`OnlineForecaster` keeps the last values of one series. `forecast()` reads
only those. With an adapter, every `update_every` values it takes one
gradient step on the model's own forecasting loss, on pairs (context, what
followed) cut from values that have already been observed.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .adapters import LoRA, inject
from .replay import ReservoirReplay

__all__ = ["OnlineForecaster", "rolling_origin_evaluation", "ADAPTABLE"]

# Architectures whose forecasting loss can be trained here, and with what.
ADAPTABLE = {"chronos-bolt": ("lora",), "chronos-2": ("lora",), "chronos-3": ("lora",)}


class OnlineForecaster:
    """Quantile forecasts of one series, updated value by value.

        forecaster = OnlineForecaster(model, prediction_length=24, adapter=LoRA(rank=4))
        for value in series:
            quantiles = forecaster.forecast()     # (levels, 24), from the values so far
            forecaster.update(value)              # the next value is now known

    `adapter=None` (default) leaves the model frozen: `update` only stores
    the value. With a `LoRA` the encoder gets adapters and they are trained
    online (PyTorch backend; the architectures in `ADAPTABLE`: Chronos-Bolt,
    Chronos-2 and Chronos-3; Chronos-T5 and `from_torch` models are refused).

    Training never sees the future: a pair is the `prediction_length` newest
    observed values as target and the values before them as context. Every
    `update_every` values one step is taken on the newest pair plus up to
    `batch_size - 1` earlier pairs from a reservoir of `replay_buffer_size`.

    `context_length` bounds what is kept and read (values; older ones are
    dropped). A NaN value is a missing observation: the models mask it, in
    the context and in the target. `telemetry` counts steps and their loss.
    """

    def __init__(self, model, prediction_length: int, context_length: int = 512, adapter: LoRA | None = None,
                 learning_rate: float = 1e-5, update_every: int = 16, batch_size: int = 8, replay_buffer_size: int = 256,
                 gradient_clip: float | None = 1.0, quantile_levels=(0.1, 0.5, 0.9), min_context: int = 32, seed: int = 1):
        if "forecasting" not in model.capabilities:
            raise ValueError(f"{model!r} has no forecasting")
        limit = model.info["prediction_length"]
        if prediction_length < 1 or (limit and prediction_length > limit):
            raise ValueError(f"prediction_length must be between 1 and {limit}")
        if context_length < 1 or min_context < 1 or update_every < 1 or batch_size < 1:
            raise ValueError("context_length, min_context, update_every and batch_size must be at least 1")
        self.model, self.prediction_length, self.context_length = model, prediction_length, context_length
        self.quantile_levels, self.adapter = tuple(float(q) for q in quantile_levels), adapter
        self.update_every, self.batch_size, self.gradient_clip, self.min_context = update_every, batch_size, gradient_clip, min_context
        self._history = deque(maxlen=context_length + prediction_length)
        self._seen, self._since_step = 0, 0
        self.telemetry = {"updates": 0, "last_loss": None, "skipped_updates": 0}
        self._lora = []
        if adapter is None:
            return
        kind = model.info["architecture"]
        if model.info["backend"] != "torch" or kind not in ADAPTABLE:
            raise ValueError(f"adapting the forecaster needs the PyTorch backend and one of {sorted(ADAPTABLE)}; this model is {kind} on {model.info['backend']}")
        import torch

        self._torch, self._native = torch, model.native
        self._native.module.eval()
        for p in self._native.module.parameters():
            p.requires_grad_(False)
        self._lora = inject(self._native.encoder, adapter, torch.Generator().manual_seed(seed))
        self._trainable = [p for m in self._lora for p in (m.lora_a, m.lora_b)]
        self._optimizer = torch.optim.AdamW(self._trainable, lr=learning_rate, weight_decay=0.0)
        self.replay = ReservoirReplay(replay_buffer_size, seed) if replay_buffer_size else None

    # -- the series ------------------------------------------------------------
    def update(self, value: float) -> None:
        """The next value of the series (NaN if it was not observed)."""
        value = float(value)
        if np.isinf(value):
            raise ValueError("infinite value")
        self._history.append(value)
        self._seen += 1
        if not self._lora:
            return
        self._since_step += 1
        if self._since_step >= self.update_every and len(self._history) >= self.min_context + self.prediction_length:
            self._since_step = 0
            values = np.array(self._history)
            pair = (values[:-self.prediction_length], values[-self.prediction_length:])
            batch = [pair] + (self.replay.sample(self.batch_size - 1) if self.replay is not None else [])
            self._step(batch)
            if self.replay is not None:
                self.replay.add(*pair)

    def forecast(self) -> np.ndarray:
        """Quantiles `(len(quantile_levels), prediction_length)` of the next
        values, from the last `context_length` values given to `update`."""
        context = np.array(self._history)[-self.context_length:]
        if not np.isfinite(context).any():
            raise ValueError("no observed value yet")
        return self.model.forecast_quantiles(context, self.prediction_length, self.quantile_levels, missing="mask" if np.isnan(context).any() else "error")

    # -- learning --------------------------------------------------------------
    def _loss(self, batch):
        torch, native, module = self._torch, self._native, self._native.module
        length = max(len(c) for c, _ in batch)
        contexts = np.full((len(batch), length), np.nan)  # left-padded with missing values, as the models do
        for row, (c, _) in zip(contexts, batch):
            row[length - len(c):] = c
        x = torch.tensor(contexts, dtype=torch.float32, device=native.device)
        if native.kind == "chronos-bolt":
            width = native._info["prediction_length"]
        else:
            patch = module.chronos_config.output_patch_size
            width = -(-self.prediction_length // patch) * patch
        targets = np.full((len(batch), width), np.nan)  # the part beyond prediction_length is masked
        targets[:, :self.prediction_length] = np.stack([t for _, t in batch])
        y = torch.tensor(targets, dtype=torch.float32, device=native.device)
        if native.kind == "chronos-bolt":
            return module(context=x, target=torch.nan_to_num(y), target_mask=~torch.isnan(y)).loss
        return module(context=x, future_target=y, num_output_patches=width // patch).loss

    def _step(self, batch) -> None:
        torch = self._torch
        for m in self._lora:
            m.active = True
        try:
            loss = self._loss(batch)
        finally:
            for m in self._lora:
                m.active = False
        if not torch.isfinite(loss):
            self.telemetry["skipped_updates"] += 1
            self._optimizer.zero_grad()
            return
        loss.backward()
        if self.gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(self._trainable, self.gradient_clip)
        self._optimizer.step()
        self._optimizer.zero_grad()
        self.telemetry["updates"] += 1
        self.telemetry["last_loss"] = float(loss.detach())

    def adapter_state(self) -> dict:
        """The trained LoRA weights, as CPU tensors."""
        return {f"lora.{i}.{n}": getattr(m, f"lora_{n}").detach().cpu().clone() for i, m in enumerate(self._lora) for n in "ab"}

    def load_adapter_state(self, state: dict) -> None:
        if set(state) != set(self.adapter_state()):
            raise ValueError("these weights are of another adapter configuration")
        with self._torch.no_grad():
            for i, m in enumerate(self._lora):
                for n in "ab":
                    getattr(m, f"lora_{n}").copy_(state[f"lora.{i}.{n}"])

    def __str__(self) -> str:
        return f"OnlineForecaster({self.model.info['id']}, adapter={self.adapter})"


def rolling_origin_evaluation(forecaster, series, start: int, step: int | None = None) -> dict:
    """Forecasts `series` from successive origins and scores each forecast
    against the values that followed.

    At each origin (`start`, `start + step`, ...; `step` defaults to the
    forecaster's `prediction_length`) the forecaster has been given exactly
    the values before the origin, through `update`; it forecasts, and only
    then are the next values given to it. So a forecast, and any learning
    behind it, never uses a value at or after its origin.

    Returns `origins`, per-origin `mae` (of the level closest to 0.5), and
    over all origins: `mase` (absolute error divided by the mean absolute
    one-step change of the values before each origin), `wql` (weighted
    quantile loss: twice the pinball loss summed over the levels' mean,
    divided by the sum of absolute actual values) and `protocol`. Missing
    actual values (NaN) are not scored.
    """
    series = np.asarray(series, dtype=np.float64)
    horizon, levels = forecaster.prediction_length, np.array(forecaster.quantile_levels)
    step = step or horizon
    if start < 1 or step < 1 or start + horizon > len(series):
        raise ValueError("start and step must be at least 1 and start + prediction_length within the series")
    median = int(np.argmin(np.abs(levels - 0.5)))
    fed, origins, maes, scaled, pinball, total = 0, [], [], [], 0.0, 0.0
    for origin in range(start, len(series) - horizon + 1, step):
        for value in series[fed:origin]:
            forecaster.update(value)
        fed = origin
        quantiles = np.asarray(forecaster.forecast())
        actual = series[origin:origin + horizon]
        seen = ~np.isnan(actual)
        if not seen.any():
            continue
        error = np.abs(quantiles[median] - actual)[seen].mean()
        past = series[:origin]
        scale = np.nanmean(np.abs(np.diff(past))) if len(past) > 1 else np.nan
        diff = actual[None, seen] - quantiles[:, seen]
        pinball += float(np.maximum(levels[:, None] * diff, (levels[:, None] - 1) * diff).mean(axis=0).sum())
        total += float(np.abs(actual[seen]).sum())
        origins.append(origin)
        maes.append(float(error))
        scaled.append(float(error / scale) if scale and np.isfinite(scale) else np.nan)
    return {"origins": origins, "mae": maes, "mase": float(np.nanmean(scaled)) if scaled else float("nan"),
            "wql": 2 * pinball / total if total else float("nan"), "protocol": f"rolling origin, step {step}, horizon {horizon}"}
