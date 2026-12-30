"""Forecasting a series as it arrives, with a pretrained forecaster that can
adapt to it (docs/foundation-forecasting.md).

`OnlineForecaster` keeps the last values of one series. `forecast()` reads
only those. With an adapter, every `update_every` values it takes one
gradient step on the model's own forecasting loss, on pairs (context, what
followed) cut from values that have already been observed.
"""
from __future__ import annotations

import pickle
from collections import deque

import numpy as np

from .adapters import LoRA, inject
from .replay import ReservoirReplay
from .._checkpoint import writing

__all__ = ["OnlineForecaster", "rolling_origin_evaluation", "ADAPTABLE"]

# Architectures whose forecasting loss can be trained here, and with what.
ADAPTABLE = {"chronos-bolt": ("lora",), "chronos-2": ("lora",), "chronos-3": ("lora",)}


CHECKPOINT_FORMAT = 1


class OnlineForecaster:
    """Quantile forecasts of one series, updated value by value.

        forecaster = OnlineForecaster(model, prediction_length=24, adapter=LoRA(rank=4))
        for value in series:
            quantiles = forecaster.forecast()     # (levels, 24), from the values so far
            forecaster.update(value)              # the next value is now known

    `adapter=None` (default) leaves the model frozen: `update` only stores
    the value. With a `LoRA` the encoder gets adapters and they are trained
    online (PyTorch backend; the architectures in `ADAPTABLE`: Chronos-Bolt,
    Chronos-2 and Chronos-3, and models that bring their own loss: TimesFM
    through `load_timesfm`, or `from_torch(..., forecast_loss=...)`;
    Chronos-T5 is refused).

    Training never sees the future: a pair is the `prediction_length` newest
    observed values as target and the values before them as context. Every
    `update_every` values one step is taken on the newest pair plus up to
    `batch_size - 1` earlier pairs from a reservoir of `replay_buffer_size`.

    Several variables and covariates (Chronos-2 and Chronos-3, PyTorch):
    `variates=n` makes the series a vector of `n` values per step, forecast
    jointly: `update` takes the vector and `forecast` returns
    `(variates, levels, prediction_length)`. `past_covariates` and
    `future_covariates` are names of extra numeric series that help the
    forecast and are not forecast themselves. `update(value, covariates)`
    takes one value of each per step. The values of the `future_covariates`
    are known ahead (the calendar, a plan): `forecast(future_covariates)`
    needs their next `prediction_length` values. When adapting, the loss is
    computed on the variables only; a pair carries the covariates of its own
    steps, and the future values of a past covariate are never given to the
    model.

    Irregular sampling: the models read values at a fixed step, so with
    `frequency` (the length of one step: a number, a `timedelta` or a
    `numpy.timedelta64`) `update(value, timestamp=t)` puts each observation
    on that grid, starting at the first timestamp. Observations that fall
    in the same step are averaged, a step with none is a missing value, and
    a timestamp before the step in progress raises. `forecast()` then
    covers the steps after the one in progress; `forecast_timestamps()`
    gives where each begins.

    `context_length` bounds what is kept and read (steps; older ones are
    dropped). A NaN value is a missing observation: the models mask it, in
    the context and in the target. `telemetry` counts steps and their loss.
    `save_checkpoint` and `from_checkpoint` stop and resume it.
    """

    def __init__(self, model, prediction_length: int, context_length: int = 512, adapter: LoRA | None = None,
                 learning_rate: float = 1e-5, update_every: int = 16, batch_size: int = 8, replay_buffer_size: int = 256,
                 gradient_clip: float | None = 1.0, quantile_levels=(0.1, 0.5, 0.9), min_context: int = 32, seed: int = 1,
                 variates: int = 1, past_covariates=(), future_covariates=(), frequency=None):
        if "forecasting" not in model.capabilities:
            raise ValueError(f"{model!r} has no forecasting")
        limit = model.info["prediction_length"]
        if prediction_length < 1 or (limit and prediction_length > limit):
            raise ValueError(f"prediction_length must be between 1 and {limit}")
        if context_length < 1 or min_context < 1 or update_every < 1 or batch_size < 1 or variates < 1:
            raise ValueError("context_length, min_context, update_every, batch_size and variates must be at least 1")
        self._past_only, self._known = tuple(str(n) for n in past_covariates), tuple(str(n) for n in future_covariates)
        if len(set(self._past_only + self._known)) != len(self._past_only + self._known):
            raise ValueError("covariate names must be unique (a covariate is either past-only or known ahead)")
        joint = model.info["architecture"] in ("chronos-2", "chronos-3") and model.info["backend"] == "torch"
        if (variates > 1 or self._past_only or self._known) and not joint:
            raise ValueError(f"several variables and covariates need Chronos-2 or Chronos-3 on the PyTorch backend; this model is {model.info['architecture']}")
        self._init = dict(
            prediction_length=prediction_length, context_length=context_length, adapter=adapter, learning_rate=learning_rate,
            update_every=update_every, batch_size=batch_size, replay_buffer_size=replay_buffer_size, gradient_clip=gradient_clip,
            quantile_levels=tuple(quantile_levels), min_context=min_context, seed=seed, variates=variates,
            past_covariates=self._past_only, future_covariates=self._known, frequency=frequency)
        if frequency is not None and not frequency > frequency * 0:
            raise ValueError("frequency must be positive")
        self.frequency = frequency
        self._grid = None  # with a frequency: [first timestamp, step in progress, sum of its rows, how many observed in each]
        self.model, self.prediction_length, self.context_length, self.variates = model, prediction_length, context_length, variates
        self.quantile_levels, self.adapter = tuple(float(q) for q in quantile_levels), adapter
        self.update_every, self.batch_size, self.gradient_clip, self.min_context = update_every, batch_size, gradient_clip, min_context
        self._rows = variates + len(self._past_only) + len(self._known)  # variables, then past-only, then known covariates
        self._history = deque(maxlen=context_length + prediction_length)
        self._seen, self._since_step = 0, 0
        self.telemetry = {"updates": 0, "last_loss": None, "skipped_updates": 0}
        self._lora, self.replay = [], None
        if adapter is None:
            return
        kind = model.info["architecture"]
        if "forecast_adaptation" not in model.capabilities:
            raise ValueError(f"adapting the forecaster needs the PyTorch backend and one of {sorted(ADAPTABLE)}, or a model with a forecast_loss; "
                             f"this model is {kind} on {model.info['backend']}")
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
    def update(self, value, covariates: dict | None = None, timestamp=None) -> None:
        """The next step of the series: a number (or `variates` numbers), NaN
        where it was not observed, and one value of every covariate. With
        `frequency`, an observation made at `timestamp`."""
        if (timestamp is None) != (self.frequency is None):
            raise ValueError("timestamp goes with frequency: give both or neither")
        row = np.empty(self._rows)
        row[:self.variates] = np.asarray(value, dtype=np.float64).reshape(-1) if self.variates > 1 or np.ndim(value) else float(value)
        names = self._past_only + self._known
        if set(covariates or {}) != set(names):
            raise ValueError(f"update needs one value of each covariate {list(names)}; got {sorted(covariates or {})}")
        for k, name in enumerate(names):
            row[self.variates + k] = float(covariates[name])
        if np.isinf(row).any():
            raise ValueError("infinite value")
        if timestamp is None:
            return self._push(row)
        if self._grid is None:
            self._grid = [timestamp, 0, np.zeros(self._rows), np.zeros(self._rows)]
        first, cell, total, count = self._grid
        index = int(np.floor((timestamp - first) / self.frequency))
        if index < cell:
            raise ValueError(f"timestamp {timestamp!r} is before the step in progress; observations must arrive in time order, up to one step")
        self._move(index)
        seen = ~np.isnan(row)
        self._grid[2][seen] += row[seen]
        self._grid[3][seen] += 1

    def _move(self, index: int) -> None:
        """Makes grid step `index` the one in progress, closing those before it."""
        cell = self._grid[1]
        if index > cell:
            self._push(self._open())
            for _ in range(min(index - cell - 1, self._history.maxlen)):  # steps with no observation
                self._push(np.full(self._rows, np.nan))
            self._grid[1:] = [index, np.zeros(self._rows), np.zeros(self._rows)]

    def _open(self) -> np.ndarray:
        """The step in progress: the mean of what was observed in it."""
        _, _, total, count = self._grid
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    def forecast_timestamps(self):
        """Where each forecast step begins (with `frequency`)."""
        if self._grid is None:
            raise ValueError("no observation with a timestamp yet")
        return [self._grid[0] + (self._grid[1] + 1 + k) * self.frequency for k in range(self.prediction_length)]

    def _push(self, row) -> None:
        self._history.append(row)
        self._seen += 1
        if not self._lora:
            return
        self._since_step += 1
        if self._since_step >= self.update_every and len(self._history) >= self.min_context + self.prediction_length:
            self._since_step = 0
            values = np.stack(self._history, axis=1)  # (rows, steps)
            pair = (values[:, :-self.prediction_length], values[:, -self.prediction_length:])
            batch = [pair] + (self.replay.sample(self.batch_size - 1) if self.replay is not None else [])
            self._step(batch)
            if self.replay is not None:
                self.replay.add(*pair)

    @property
    def ready(self) -> bool:
        """Whether there is anything to forecast from: an observed value in
        the last `context_length` steps. With timestamps, a long silence can
        empty the context of a forecaster that had values before."""
        steps = list(self._history)[-self.context_length:] + ([self._open()] if self._grid is not None else [])
        return bool(steps) and bool(np.isfinite(np.stack(steps, axis=1)[:self.variates, -self.context_length:]).any())

    def forecast(self, future_covariates: dict | None = None) -> np.ndarray:
        """Quantiles `(len(quantile_levels), prediction_length)` of the next
        values, from the last `context_length` steps given to `update`; with
        `variates > 1`, `(variates, levels, prediction_length)`.
        `future_covariates`: name -> the next `prediction_length` values of
        each covariate declared as known ahead."""
        steps = list(self._history) + ([self._open()] if self._grid is not None else [])
        if not steps:
            raise ValueError("no observed value yet")
        values = np.stack(steps, axis=1)[:, -self.context_length:]
        context = values[0] if self.variates == 1 else values[:self.variates]
        if not np.isfinite(context).any():
            raise ValueError(f"no observed value in the last {self.context_length} steps; see `ready`")
        if set(future_covariates or {}) != set(self._known):
            raise ValueError(f"forecast needs the next {self.prediction_length} values of {list(self._known)}; got {sorted(future_covariates or {})}")
        names = self._past_only + self._known
        past = {name: values[self.variates + k] for k, name in enumerate(names)} or None
        return self.model.forecast_quantiles(context, self.prediction_length, self.quantile_levels, past_covariates=past,
                                             future_covariates=future_covariates or None, missing=self._missing(context))

    def _missing(self, context) -> str:
        if not np.isnan(context).any():
            return "error"
        return "mask" if self.model.info["architecture"] in ADAPTABLE or self.model.info["architecture"] == "chronos-t5" else "ffill"  # custom models never see NaN

    # -- learning --------------------------------------------------------------
    def _loss(self, batch):
        torch, native, module, rows = self._torch, self._native, self._native.module, self._rows
        batch = [(np.atleast_2d(c), np.atleast_2d(t)) for c, t in batch]  # a pair of one variable may be 1-D
        if native.kind == "custom":  # a from_torch model with its own loss: one variable, no padding, no missing values
            batch = [(c, t) for c, t in batch if np.isfinite(c).all() and np.isfinite(t).all()]
            if not batch:
                return torch.tensor(float("nan"))
            as_tensor = lambda a: torch.tensor(a, dtype=torch.float32, device=native.device)  # noqa: E731
            return native.forecast_loss([as_tensor(c[0]) for c, _ in batch], as_tensor(np.stack([t[0] for _, t in batch])))
        length = max(c.shape[1] for c, _ in batch)
        contexts = np.full((len(batch) * rows, length), np.nan)  # left-padded with missing values, as the models do
        for k, (c, _) in enumerate(batch):
            contexts[k * rows:(k + 1) * rows, length - c.shape[1]:] = c
        x = torch.tensor(contexts, dtype=torch.float32, device=native.device)
        if native.kind == "chronos-bolt":
            width = native._info["prediction_length"]
        else:
            patch = module.chronos_config.output_patch_size
            width = -(-self.prediction_length // patch) * patch
        horizon, known = self.prediction_length, len(self._known)
        targets = np.full((len(batch) * rows, width), np.nan)  # masked beyond prediction_length and on covariate rows
        ahead = np.full((len(batch) * rows, width), np.nan)    # what is known ahead: only the covariates declared so
        for k, (_, t) in enumerate(batch):
            targets[k * rows:k * rows + self.variates, :horizon] = t[:self.variates]
            if known:
                ahead[(k + 1) * rows - known:(k + 1) * rows, :horizon] = t[rows - known:]
        y = torch.tensor(targets, dtype=torch.float32, device=native.device)
        if native.kind == "chronos-bolt":
            return module(context=x, target=torch.nan_to_num(y), target_mask=~torch.isnan(y)).loss
        extra = {}
        if rows > 1:  # the rows of one pair form a group: the model mixes information inside it only
            extra["group_ids"] = torch.arange(len(batch), device=native.device).repeat_interleave(rows)
        if known:
            extra["future_covariates"] = torch.tensor(ahead, dtype=torch.float32, device=native.device)
        return module(context=x, future_target=y, num_output_patches=width // patch, **extra).loss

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
        """Copy into the model the LoRA weights of an `adapter_state()` dict. ValueError if its entries are
        not those of this adapter configuration."""
        if set(state) != set(self.adapter_state()):
            raise ValueError("these weights are of another adapter configuration")
        with self._torch.no_grad():
            for i, m in enumerate(self._lora):
                for n in "ab":
                    getattr(m, f"lora_{n}").copy_(state[f"lora.{i}.{n}"])

    # -- stopping and resuming ---------------------------------------------------
    def save_checkpoint(self, path) -> None:
        """Saves everything needed to continue with `from_checkpoint`: the
        steps kept, the counters, and with an adapter its weights, the
        optimiser, the stored pairs and the random generators. Not the
        pretrained weights. The file holds pickled objects: load only
        checkpoints you trust."""
        info = self.model.info
        state = {
            "format": CHECKPOINT_FORMAT, "learner": type(self).__name__, "backend": info["backend"],
            "model": {k: info[k] for k in ("id", "revision", "architecture")},
            "model_load_args": self.model._load_args, "model_rebuild": self.model._rebuild, "init": self._init,
            "history": list(self._history), "grid": self._grid, "seen": self._seen, "since_step": self._since_step, "telemetry": dict(self.telemetry),
        }
        if self._lora:
            torch, device = self._torch, self._native.device
            state.update(adapter=self.adapter_state(), optimizer=self._optimizer.state_dict(), replay=self.replay,
                         rng=(torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
            with writing(path) as f:
                return torch.save(state, f)
        with writing(path) as f:
            pickle.dump(state, f)

    @classmethod
    def from_checkpoint(cls, path, model=None, device: str | None = None):
        """The forecaster saved by `save_checkpoint`, ready to continue. The
        base model is loaded again from its id and revision, on `device`
        (default: where it was); a `from_torch` model must be built again
        and passed as `model`. With an adapter the model must be freshly
        loaded."""
        with open(path, "rb") as f:
            zipped = f.read(2) == b"PK"  # torch.save writes a zip archive
        if zipped:
            import torch

            state = torch.load(path, weights_only=False, map_location="cpu")
        else:
            with open(path, "rb") as f:
                state = pickle.load(f)
        if not isinstance(state, dict) or state.get("learner") != cls.__name__:
            raise ValueError("not an OnlineForecaster checkpoint")
        if state["format"] > CHECKPOINT_FORMAT:
            raise ValueError(f"checkpoint format {state['format']} is newer than this version of fugaxml reads ({CHECKPOINT_FORMAT})")
        from .continual import _checkpoint_model

        forecaster = cls(_checkpoint_model(state, model, device), **state["init"])
        forecaster._history.extend(state["history"])
        forecaster._grid = state.get("grid")
        forecaster._seen, forecaster._since_step, forecaster.telemetry = state["seen"], state["since_step"], dict(state["telemetry"])
        if forecaster._lora:
            torch = forecaster._torch
            forecaster.load_adapter_state(state["adapter"])
            forecaster._optimizer.load_state_dict(state["optimizer"])
            forecaster.replay = state["replay"]
            cpu_rng, cuda_rng = state["rng"]
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None and forecaster._native.device.type == "cuda":
                torch.cuda.set_rng_state(cuda_rng, forecaster._native.device)
        return forecaster

    def __str__(self) -> str:
        return f"OnlineForecaster({self.model.info['id']}, adapter={self.adapter})"


def rolling_origin_evaluation(forecaster, series, start: int, step: int | None = None, covariates: dict | None = None,
                              timestamps=None) -> dict:
    """Forecasts `series` from successive origins and scores each forecast
    against the values that followed.

    At each origin (`start`, `start + step`, ...; `step` defaults to the
    forecaster's `prediction_length`) the forecaster has been given exactly
    the values before the origin, through `update`; it forecasts, and only
    then are the next values given to it. So a forecast, and any learning
    behind it, never uses a value at or after its origin.

    `series` is `(steps,)`, or `(variates, steps)` for a forecaster with
    several variables. `covariates`: name -> `(steps,)` for every covariate
    of the forecaster; of those it declared as known ahead, the values of
    the steps being forecast are given to `forecast`, of the others never.

    Returns `origins`, per-origin `mae` (of the level closest to 0.5), and
    over all origins: `mase` (absolute error divided by the mean absolute
    one-step change of the values before each origin), `wql` (weighted
    quantile loss: twice the pinball loss summed over the levels' mean,
    divided by the sum of absolute actual values) and `protocol`. Missing
    actual values (NaN) are not scored. With several variables each is
    scored on its own and the scores are averaged.

    `timestamps` (one per value, in time order; a forecaster with
    `frequency`, one variable, no covariates): `series` holds observations
    made at those times. Origins, `start` and `step` then count steps of
    the forecaster's grid, which begins at the first timestamp; at an origin
    the forecaster has been given the observations made before that step
    begins, and its forecast is scored against the mean of the observations
    of each later step. Steps without observations are not scored, and an
    origin at which the forecaster has no observation in its context (after
    a silence longer than the context) is skipped and counted in
    `skipped_origins`.
    """
    series = np.asarray(series, dtype=np.float64)
    timed = timestamps is not None
    if timed:
        if getattr(forecaster, "frequency", None) is None or series.ndim != 1 or covariates or len(timestamps) != len(series):
            raise ValueError("timestamps need a forecaster with a frequency, one variable, no covariates, and one timestamp per value")
        if forecaster._grid is not None:
            raise ValueError("the forecaster has already been given observations")
        observed, first = series, timestamps[0]
        cells = np.array([int(np.floor((t - first) / forecaster.frequency)) for t in timestamps])
        if (np.diff(cells) < 0).any():
            raise ValueError("timestamps must be in time order")
        seen = ~np.isnan(observed)
        count = np.bincount(cells[seen], minlength=cells[-1] + 1)
        series = np.where(count > 0, np.bincount(cells[seen], observed[seen], minlength=cells[-1] + 1) / np.maximum(count, 1), np.nan)
    many = series.ndim == 2
    series = np.atleast_2d(series)
    covariates = {name: np.asarray(values, dtype=np.float64) for name, values in (covariates or {}).items()}
    steps = series.shape[1]
    if any(values.shape != (steps,) for values in covariates.values()):
        raise ValueError(f"every covariate needs one value per step of the series ({steps})")
    horizon, levels = forecaster.prediction_length, np.array(forecaster.quantile_levels)
    known = getattr(forecaster, "_known", ())
    step = step or horizon
    if start < 1 or step < 1 or start + horizon > steps:
        raise ValueError("start and step must be at least 1 and start + prediction_length within the series")
    median = int(np.argmin(np.abs(levels - 0.5)))
    fed, origins, maes, scaled, pinball, total, skipped = 0, [], [], [], 0.0, 0.0, 0
    for origin in range(start, steps - horizon + 1, step):
        while timed and fed < len(cells) and cells[fed] < origin:
            forecaster.update(observed[fed], timestamp=timestamps[fed])
            fed += 1
        if timed:
            forecaster._move(origin - 1)  # time has reached the origin even if the last steps brought nothing
            if not forecaster.ready:
                skipped += 1
                continue
        for t in range(fed, 0 if timed else origin):
            value = series[:, t] if many else series[0, t]
            forecaster.update(value, {name: values[t] for name, values in covariates.items()}) if covariates else forecaster.update(value)
        fed = fed if timed else origin
        ahead = {name: covariates[name][origin:origin + horizon] for name in known}
        quantiles = np.asarray(forecaster.forecast(ahead) if ahead else forecaster.forecast()).reshape(len(series), len(levels), horizon)
        errors, ratios = [], []
        for v in range(len(series)):
            actual = series[v, origin:origin + horizon]
            seen = ~np.isnan(actual)
            if not seen.any():
                continue
            error = np.abs(quantiles[v, median] - actual)[seen].mean()
            past = series[v, :origin]
            scale = np.nanmean(np.abs(np.diff(past))) if len(past) > 1 else np.nan
            diff = actual[None, seen] - quantiles[v][:, seen]
            pinball += float(np.maximum(levels[:, None] * diff, (levels[:, None] - 1) * diff).mean(axis=0).sum())
            total += float(np.abs(actual[seen]).sum())
            errors.append(float(error))
            ratios.append(float(error / scale) if scale and np.isfinite(scale) else np.nan)
        if not errors:
            continue
        origins.append(origin)
        maes.append(float(np.mean(errors)))
        scaled.append(float(np.nanmean(ratios)) if np.isfinite(ratios).any() else np.nan)
    return {"origins": origins, "mae": maes, "mase": float(np.nanmean(scaled)) if scaled else float("nan"),
            "wql": 2 * pinball / total if total else float("nan"), "skipped_origins": skipped, "protocol": f"rolling origin, step {step}, horizon {horizon}" + (f", on a grid of {forecaster.frequency}" if timed else "")}
