"""Pretrained foundation models as encoders for online learners.

    from fugaxml.foundation import FoundationModel, OnlineTransferLearner

`FoundationModel.from_pretrained` loads a model (Hugging Face Hub id or local
directory). `OnlineTransferLearner` puts any FugaxML classifier or regressor
on top of its embeddings. The encoder is frozen: only the model on top learns.

Two backends run the model:

- `torch`: PyTorch with the official `chronos-forecasting` package
  (`pip install "fugaxml[foundation]"`). Faster, batched, CPU or GPU.
- `candle`: built into fugaxml, in Rust. Nothing to install, CPU only.

The default, `auto`, is `torch` when it is installed and `candle` otherwise.
Supported and tested (time series, one variable): Chronos-T5 on both backends;
Chronos-Bolt, Chronos-2 and Chronos-3 on `torch`. The model ids are in
docs/foundation.md.
"""

from __future__ import annotations

import importlib.util
import os
import urllib.request

import numpy as np

from .. import _core
from ..core import Instance, LabeledInstance, RegressionInstance
from ..stream import Schema

if not hasattr(_core, "FoundationModel"):
    raise ImportError("this build of fugaxml has no foundation models (built without the 'foundation' feature)")

__all__ = ["FoundationModel", "OnlineTransferLearner", "OnlineAdapterLearner", "DriftAwareFoundationLearner", "LoRA", "OnlineInContextLearner", "OnlineForecaster", "rolling_origin_evaluation", "load_timesfm", "load_moment", "load_timestral", "load_text_encoder", "FoundationAutoML"]


def _download(url: str, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "fugaxml"})
    # Private and gated models need the user's token.
    if os.environ.get("HF_TOKEN"):
        request.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    # A temporary name, so an interrupted download is never taken for a file.
    tmp = f"{path}.part{os.getpid()}"
    try:
        with urllib.request.urlopen(request) as response, open(tmp, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# Commit and licence of each tested model. The Chronos-T5 ones have the same
# pin in KNOWN_MODELS (registry.rs); the other families run on torch only.
_PINNED = {
    "amazon/chronos-t5-tiny": ("29d808298f1a62493e7b9a5e08529d0d930fa189", "Apache-2.0"),
    "amazon/chronos-t5-mini": ("bd6a4fde8403b8469acd0abd52852b29dbe61c7b", "Apache-2.0"),
    "amazon/chronos-t5-small": ("a971ba21945c4f1796b17a91fe69214b5f4ad472", "Apache-2.0"),
    "amazon/chronos-bolt-tiny": ("a0e552de83495b5c28c14c71c374f3e33280b340", "Apache-2.0"),
    "amazon/chronos-bolt-mini": ("251268337516a88e253628c43e1d26ec577b376b", "Apache-2.0"),
    "amazon/chronos-bolt-small": ("772f3d25d38aec6d914c8949dab4462e2d46f5d8", "Apache-2.0"),
    "autogluon/chronos-2-small": ("ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a", "Apache-2.0"),
    "amazon/chronos-2": ("29ec3766d36d6f73f0696f85560a422f50e8498c", "Apache-2.0"),
    "amazon/chronos-3-tiny": ("2e83f1493447bff4ff28c9e810298afca3d52273", "Apache-2.0"),
    "amazon/chronos-3-mini": ("5cb6b99d5bc3d8c2817dd54045e683835aba4746", "Apache-2.0"),
    "amazon/chronos-3-small": ("807c03969daac1d7048aa2af2b7dadcee11d4747", "Apache-2.0"),
}
# Pipeline class of the official package -> the architecture name in `info`.
_ARCHITECTURES = {
    "ChronosPipeline": "chronos-t5", "ChronosBoltPipeline": "chronos-bolt",
    "Chronos2Pipeline": "chronos-2", "Chronos3Pipeline": "chronos-3",
}


def _impute(x: np.ndarray, missing: str, masks: bool) -> np.ndarray:
    """What to give the model for a series (or `(variates, length)`) that may
    have NaN, by the caller's choice: "error", "mask" (the model's own
    handling of NaN, where it has one) or "ffill" (the last observed value,
    which uses the past only; values before the first observed one are cut)."""
    if missing not in ("error", "mask", "ffill"):
        raise ValueError('missing must be "error", "mask" or "ffill"')
    if missing == "error":
        _check_finite(np.atleast_2d(x))
        return x
    if x.shape[-1] == 0 or np.isinf(x).any():
        raise ValueError("series is empty or has infinite values")
    gaps = np.isnan(x)
    if not gaps.any():
        return x
    if gaps.all(axis=-1).any():
        raise ValueError("a series with no observed value cannot be used")
    if missing == "mask":
        if not masks:
            raise ValueError('this backend has no handling of missing values: pass missing="ffill" or use backend="torch"')
        return x
    rows = np.atleast_2d(x)
    last = np.maximum.accumulate(np.where(~np.isnan(rows), np.arange(rows.shape[1]), -1), axis=1)  # index of the last observed value
    start = int((last < 0).sum(axis=1).max())  # the first position where every row has one
    filled = np.take_along_axis(rows, np.maximum(last, 0), axis=1)[:, start:]
    return filled if x.ndim == 2 else filled[0]


def _statistics(rows: np.ndarray, lengths, patches: int) -> np.ndarray:
    """What scaling each series removes, as features: every variable of each
    row is cut into `patches` pieces, and the mean, the standard deviation,
    the minimum and the maximum of each piece are put side by side (the
    absolute statistics of arXiv 2510.26777)."""
    out, start = [], 0
    for length in lengths:
        for piece in np.array_split(rows[:, start:start + length], patches, axis=1):
            out += [piece.mean(axis=1), piece.std(axis=1), piece.min(axis=1), piece.max(axis=1)]
        start += length
    return np.stack(out, axis=1)


def _check_statistics(statistics: int, lengths, missing: str) -> None:
    if statistics < 0 or (statistics and min(lengths) < statistics):
        raise ValueError(f"statistics is a number of pieces, from 1 to the length of the shortest variable ({min(lengths)}); 0 for none")
    if statistics and missing != "error":
        raise ValueError("statistics need instances without missing values")


def _lengths(variates, width: int) -> list:
    """The length of each variable of an instance of `width` values:
    `variates` is how many (of the same length) or their lengths."""
    if isinstance(variates, (int, np.integer)):
        if width % variates:
            raise ValueError(f"{width} values cannot be split into {variates} variables of the same length")
        return [width // variates] * int(variates)
    lengths = [int(v) for v in variates]
    if sum(lengths) != width:
        raise ValueError(f"{width} values cannot be split into variables of lengths {lengths}")
    return lengths


def _by_length(lengths: list) -> list:
    """(length, positions of the variables of that length, their columns in
    an instance), so that variables of one length go through the model together."""
    starts = np.cumsum([0] + lengths)
    groups = []
    for length in sorted(set(lengths)):
        variables = [k for k, v in enumerate(lengths) if v == length]
        groups.append((length, variables, np.concatenate([np.arange(starts[k], starts[k] + length) for k in variables])))
    return groups


def _on_grid(rows: np.ndarray, lengths: list) -> np.ndarray:
    """One row per variable, all on the steps of the longest. The variables
    cover the same span of time, so each value of a shorter one goes at its
    moment (the last value at the last step) and is repeated over the steps
    since the value before it."""
    longest = max(lengths)
    out = np.empty((len(rows), len(lengths), longest))
    start = 0
    for k, length in enumerate(lengths):
        moments = -(-np.arange(1, length + 1) * longest // length) - 1
        out[:, k] = np.repeat(rows[:, start:start + length], np.diff(moments, prepend=-1), axis=1)
        start += length
    return out.reshape(len(rows) * len(lengths), -1)


def _check_finite(x: np.ndarray) -> None:
    bad = np.flatnonzero(~np.isfinite(x).all(axis=-1).reshape(-1))
    if x.shape[-1] == 0 or len(bad):
        raise ValueError(f"row {bad[0] if len(bad) else 0}: series is empty or has NaN or infinite values; impute them first (or see the `missing` option)")


class _TorchChronos:
    """The official PyTorch implementation behind the methods of the native model."""

    def __init__(self, model_id, revision, cache_dir, offline, device):
        import torch
        from chronos import BaseChronosPipeline

        pinned = _PINNED.get(model_id)
        revision = revision or (pinned[0] if pinned else None)
        # float32 on every device: Chronos-3 would otherwise load in float16 on
        # CUDA, where the head and the adapters (float32) could not train it.
        kwargs = {"dtype": torch.float32, **({} if cache_dir is None else {"cache_dir": cache_dir})}
        self._torch = torch
        # The base class reads the architecture from config.json.
        self._pipe = BaseChronosPipeline.from_pretrained(
            model_id, revision=revision, device_map=device, local_files_only=offline, **kwargs
        )
        self.kind = _ARCHITECTURES.get(type(self._pipe).__name__)
        if self.kind is None:
            raise ValueError(f"{model_id}: {type(self._pipe).__name__} is not supported ({sorted(_ARCHITECTURES.values())} are)")
        # `module` holds every pretrained weight; `encoder` is its encoder stack.
        self.module = t5 = self._pipe.model.model if self.kind == "chronos-t5" else self._pipe.model
        self.encoder, self.device = t5.encoder, self._pipe.model.device
        self._info = {
            "id": model_id,
            "revision": revision,
            "architecture": self.kind,
            "license": pinned[1] if pinned and revision == pinned[0] else None,
            "sha256": None,
            "n_parameters": sum(p.numel() for p in t5.parameters()),
            "embedding_dim": t5.config.d_model,
            "context_length": self._pipe.model_context_length,
            "prediction_length": self._pipe.model_prediction_length,
            "backend": "torch",
            "device": str(device),
            # "adaptation": the encoder can be trained (OnlineAdapterLearner); "forecast_adaptation": so can its forecasts (OnlineForecaster).
            "capabilities": ["embedding", "forecasting", "adaptation"] + (["forecast_adaptation"] if self.kind != "chronos-t5" else []),
        }

    def info(self) -> dict:
        return dict(self._info)

    def embed(self, x: np.ndarray, masked: bool = False, joint: int = 0) -> np.ndarray:
        """`joint=n`: every `n` consecutive rows are the variables of one
        instance and are encoded as a group (Chronos-2 and Chronos-3)."""
        if not masked:
            _check_finite(x)
        out = np.empty((len(x), self._info["embedding_dim"]))
        size = max(64 // joint, 1) * joint if joint else 64  # a group is never split between two passes
        # Rows have the same length, so a batch needs no padding and equals row by row.
        with self._torch.no_grad():
            for start in range(0, len(x), size):
                batch = self._torch.tensor(x[start:start + size], dtype=self._torch.float32)
                groups = self._torch.arange(len(batch) // joint).repeat_interleave(joint) if joint else None
                pooled = self.pooled(batch, groups) if masked else self.states(batch, groups).mean(dim=1)
                out[start:start + size] = pooled.double().cpu().numpy()
        return out

    def pooled(self, x, groups=None):
        """Mean of the encoder output over the positions that hold observed
        values, for series that may have NaN (missing values): `(rows,
        embedding_dim)`. A position is left out when the model itself masks
        it: a missing value for Chronos-T5, a patch with no observed value
        for the others. Without NaN this is the plain mean of `states`."""
        torch = self._torch
        if not torch.isnan(x).any():
            return self.states(x, groups).mean(dim=1)
        if groups is not None:
            groups = groups.to(self.device)
        if self.kind == "chronos-t5":
            ids, mask, _ = self._pipe.tokenizer.context_input_transform(x)
            states = self.encoder(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).last_hidden_state
        else:
            x = x[..., -self._info["context_length"]:].to(self.device)
            if self.kind == "chronos-bolt":
                states, _, _, mask = self.module.encode(context=x)
            elif self.kind == "chronos-2":
                states = self.module.encode(context=x, group_ids=groups)[0][0]
                mask = self.module._prepare_patched_context(context=x)[1]
            else:
                hidden, embedding = self.module.encode(context=x, group_ids=groups)
                states = hidden[:, -embedding.inputs_embeds.shape[1]:]
                mask = embedding.attention_mask
        mask = mask.to(self.device) > 0
        if mask.shape[1] < states.shape[1]:  # the special positions after the series ([REG], the forecast patch) always count
            mask = torch.cat([mask, mask.new_ones(len(mask), states.shape[1] - mask.shape[1])], dim=1)
        weights = mask[:, -states.shape[1]:].to(states.dtype).unsqueeze(-1)
        return (states * weights).sum(dim=1) / weights.sum(dim=1)

    def states(self, x, groups=None):
        """Encoder output `(rows, positions, embedding_dim)` for a float32
        tensor of series; gradients follow the caller's mode. `groups`
        (Chronos-2 and Chronos-3): one id per row; rows with the same id
        attend to each other, as the variables of one series. These are the
        positions the official `embed` returns: for Chronos-T5 one per value
        plus the end token; for Chronos-Bolt one per patch plus its [REG]
        token; for Chronos-2 and Chronos-3 those plus one forecast patch."""
        if self.kind == "chronos-t5":
            ids, mask, _ = self._pipe.tokenizer.context_input_transform(x)
            return self.encoder(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).last_hidden_state
        x = x[..., -self._info["context_length"]:].to(self.device)
        if self.kind == "chronos-bolt":
            return self.module.encode(context=x)[0]
        # Without group ids each series is encoded on its own.
        if groups is not None:
            groups = groups.to(self.device)
        if self.kind == "chronos-2":
            return self.module.encode(context=x, group_ids=groups)[0][0]
        hidden, embedding = self.module.encode(context=x, group_ids=groups)
        return hidden[:, -embedding.inputs_embeds.shape[1]:]  # the positions before these are not the series

    def forecast_quantiles(self, context: np.ndarray, horizon: int, levels: list, past_covariates=None, future_covariates=None) -> np.ndarray:
        """For the models that predict quantiles directly (all but Chronos-T5).
        `context` is one series, or `(variates, length)` for Chronos-2 and
        Chronos-3, which then return `(variates, levels, horizon)`. NaN are
        missing values, masked by the model."""
        trained = self._pipe.quantiles
        if not 1 <= horizon <= self._info["prediction_length"] or any(not trained[0] <= q <= trained[-1] for q in levels):
            raise ValueError(
                f"prediction_length must be between 1 and {self._info['prediction_length']} "
                f"and quantile levels within [{trained[0]}, {trained[-1]}]"
            )
        series = self._torch.tensor(context, dtype=self._torch.float32)
        if self.kind == "chronos-bolt":
            quantiles = self._pipe.predict_quantiles(series, horizon, quantile_levels=levels)[0][0]
        else:  # a list of items in, a list of (variates, horizon, levels) out
            item = series if past_covariates is None else {
                "target": context, "past_covariates": past_covariates, **({"future_covariates": future_covariates} if future_covariates else {})}
            quantiles = self._pipe.predict_quantiles([item], horizon, quantile_levels=levels)[0][0]
            if context.ndim == 2:
                return quantiles.permute(0, 2, 1).double().cpu().numpy()
            quantiles = quantiles[0]
        return quantiles.T.double().cpu().numpy()

    def forecast(self, context: np.ndarray, horizon: int, n_samples: int, seed: int) -> np.ndarray:
        if self.kind != "chronos-t5":
            raise ValueError(f"{self.kind} predicts quantiles, not sample paths: use forecast_quantiles")
        if horizon < 1 or n_samples < 1:
            raise ValueError("prediction_length and num_samples must be at least 1")
        self._torch.manual_seed(seed)  # sets PyTorch's global generator
        paths = self._pipe.predict(self._torch.tensor(context, dtype=self._torch.float32), horizon, num_samples=n_samples)
        return paths[0].double().cpu().numpy()


class _TorchModule:
    """Any PyTorch encoder, behind the methods of the native model (`from_torch`)."""

    def __init__(self, module, encode, embedding_dim, name, encoder, forecast=None, forecast_loss=None):
        import torch

        self._torch, self._encode, self._forecast, self.forecast_loss, self.kind = torch, encode, forecast, forecast_loss, "custom"
        self.module, self.encoder = module.eval(), encoder if encoder is not None else module
        first = next(module.parameters(), None)
        self.device = first.device if first is not None else torch.device("cpu")
        self._info = {
            "id": name, "revision": None, "architecture": "custom", "license": None, "sha256": None,
            "n_parameters": sum(p.numel() for p in module.parameters()), "embedding_dim": int(embedding_dim),
            "context_length": None, "prediction_length": None, "backend": "torch", "device": str(self.device),
            "capabilities": ["embedding"] + (["forecasting"] if forecast is not None else []) + ["adaptation"]
                            + (["forecast_adaptation"] if forecast_loss is not None else []),
        }

    def info(self) -> dict:
        return dict(self._info)

    def states(self, x, groups=None):
        out = self._encode(x.to(self.device))
        if out.ndim not in (2, 3) or out.shape[0] != x.shape[0] or out.shape[-1] != self._info["embedding_dim"]:
            raise ValueError(
                f"encode returned shape {tuple(out.shape)} for {x.shape[0]} series; expected "
                f"(rows, {self._info['embedding_dim']}) or (rows, positions, {self._info['embedding_dim']})"
            )
        return out.float() if out.ndim == 3 else out.float().unsqueeze(1)

    embed = _TorchChronos.embed

    def pooled(self, x, groups=None):
        if self._torch.isnan(x).any():
            raise ValueError("a from_torch model has no mask for missing values here: impute them, or make `encode` handle them and return one embedding per row")
        return self.states(x).mean(dim=1)

    def forecast(self, *args):
        if self._forecast is None:
            raise ValueError("this model has no forecasting (it was built with from_torch)")
        raise ValueError("this model gives quantiles, not sample paths: use forecast_quantiles")

    def forecast_quantiles(self, context: np.ndarray, horizon: int, levels: list) -> np.ndarray:
        if horizon < 1:
            raise ValueError("prediction_length must be at least 1")
        with self._torch.no_grad():
            out = self._forecast(self._torch.tensor(context, dtype=self._torch.float32, device=self.device), horizon, list(levels))
        out = np.asarray(out.detach().cpu() if hasattr(out, "detach") else out, dtype=np.float64)
        if out.shape != (len(levels), horizon):
            raise ValueError(f"forecast returned shape {out.shape}; expected (quantile levels, prediction_length) = ({len(levels)}, {horizon})")
        return out


class FoundationModel:
    """A pretrained model. Build it with `from_pretrained`, or with
    `from_torch` for a PyTorch encoder of your own."""

    def __init__(self, native, load_args: tuple):
        self.native = native
        self._load_args = load_args
        self._rebuild = None  # (loader, keyword arguments) for a model made by fugaxml.foundation.loaders
        self.info: dict = native.info()

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        revision: str | None = None,
        sha256: str | None = None,
        cache_dir: str | None = None,
        offline: bool = False,
        backend: str = "auto",
        device: str = "cpu",
        frozen: bool = True,
    ) -> "FoundationModel":
        """Loads a Hub model (`owner/name`) or a local directory holding
        `config.json` and `model.safetensors`.

        Known models load at a pinned revision and their weights are checked
        against a built-in SHA-256. For other models pass `revision` (a commit
        hash) and `sha256` to get the same guarantees. Files are cached in
        `cache_dir` (default `$FUGAXML_CACHE` or `~/.cache/fugaxml`);
        `offline=True` (or `HF_HUB_OFFLINE=1`) never touches the network.

        `backend`: "torch", "candle" or "auto" (torch if `chronos-forecasting`
        is installed). With torch, `device` may be "cuda" or "mps", files go
        to the Hugging Face cache and `sha256` is not available.
        """
        if backend == "auto":
            backend = "torch" if importlib.util.find_spec("chronos") else "candle"
        if backend not in ("torch", "candle"):
            raise ValueError(f"backend '{backend}' is not available ('auto', 'torch' or 'candle')")
        if backend == "candle" and device != "cpu":
            raise ValueError(f"device '{device}' needs backend='torch'; candle runs on 'cpu' only")
        if backend == "torch" and sha256 is not None:
            raise ValueError("sha256 is only checked by backend='candle'")
        if not frozen:
            raise ValueError("training a foundation model is not available; only frozen=True")
        cache_dir = None if cache_dir is None else os.fspath(cache_dir)
        model_id = os.fspath(model_id)
        offline = offline or os.environ.get("HF_HUB_OFFLINE") == "1"
        if backend == "torch":
            native = _TorchChronos(model_id, revision, cache_dir, offline, device)
            return cls(native, (model_id, revision, None, cache_dir, backend, device))
        for url, path in _core.foundation_missing_files(model_id, revision, cache_dir):
            if offline:
                raise OSError(f"offline and not in the cache: {path}")
            _download(url, os.fspath(path))
        args = (model_id, revision, sha256, cache_dir)
        return cls(_core.FoundationModel.from_pretrained(*args, offline=True), args + (backend, device))

    @classmethod
    def from_torch(cls, module, encode, embedding_dim: int, name: str = "custom", encoder=None, forecast=None,
                   forecast_loss=None) -> "FoundationModel":
        """Wraps any PyTorch encoder, so that every learner of this package
        works with it.

        `module` holds the pretrained weights, already on its device.
        `encode` takes a float32 tensor `(rows, length)` on that device and
        returns `(rows, embedding_dim)` or `(rows, positions, embedding_dim)`
        (the mean over positions is the embedding); it must not disable
        gradients, or `OnlineAdapterLearner` cannot adapt the model.
        `encoder` is the part of `module` that LoRA adapters go into (default:
        all of it); name its linear layers in `LoRA(target_modules=...)`.

        `forecast` (optional) gives the model forecasting. It is called as
        `forecast(context, prediction_length, quantile_levels)`, without
        gradients, with one series as a float32 tensor `(length,)` on the
        module's device and a list of levels, and returns
        `(len(quantile_levels), prediction_length)` (a tensor or an array).
        The model then lists "forecasting" in `capabilities` and
        `forecast_quantiles` and a frozen `OnlineForecaster` work with it.
        NaN never reach it: `missing="ffill"` imputes before the call.

        `forecast_loss` (optional, with `forecast`) lets `OnlineForecaster`
        adapt the model. It is called with gradients as
        `forecast_loss(contexts, targets)`: `contexts` is a list of float32
        tensors `(length,)`, of different lengths, and `targets` a tensor
        `(len(contexts), prediction_length)` with what followed each; it
        returns the model's own training loss as a scalar tensor. The model
        then lists "forecast_adaptation" too. A pair with a missing value is
        not given to it.

        The result can be trained, and cannot be pickled (there is no id to
        load it again from); the loaders of `fugaxml.foundation.loaders`
        return models that can.
        """
        if forecast_loss is not None and forecast is None:
            raise ValueError("forecast_loss needs forecast")
        return cls(_TorchModule(module, encode, embedding_dim, name, encoder, forecast, forecast_loss), None)

    @property
    def capabilities(self) -> list[str]:
        return list(self.info["capabilities"])

    @property
    def embedding_dim(self) -> int:
        return self.info["embedding_dim"]

    def _check_variates(self, variates, joint: bool) -> None:
        """`variates`: how many variables, or the length of each."""
        several = isinstance(variates, (int, np.integer))
        n = variates if several else len(variates)
        if n < 1 or (joint and n == 1) or (not several and min(variates) < 1):
            raise ValueError("variates must be at least 1 (and so must each length), and joint needs several")
        if joint and not (self.info["backend"] == "torch" and self.info["architecture"] in ("chronos-2", "chronos-3")):
            raise ValueError(f"joint encoding of several variables needs Chronos-2 or Chronos-3 on the PyTorch backend; this model is {self.info['architecture']}")

    def embed(self, x, missing: str = "error", variates: int = 1, joint: bool = False) -> np.ndarray:
        """Embedding of one input (1-D, returns `(embedding_dim,)`) or of each
        row (2-D, or a list of series of different lengths; returns
        `(rows, embedding_dim)`). Deterministic, and each row is embedded on
        its own, so embedding a whole stream in one call gives exactly what
        embedding it instance by instance gives.

        Rows of different lengths are never padded: rows of the same length
        go through the model together, so no padding reaches the pooling.
        NaN values raise unless `missing` says what to do with them:
        "ffill" replaces each by the last observed value before it and cuts
        what precedes the first observed value (the row gets shorter);
        "mask" (the Chronos families on the PyTorch backend) lets the model
        treat them as not observed, and averages only the positions that
        hold observed values (a value for Chronos-T5, a patch with at least
        one observed value for the others), so the masked positions do not
        enter the embedding. A row with no observed value always raises.

        `variates=n`: each input holds `n` variables one after another
        (`n * length` values); each is embedded and the result is their
        embeddings side by side, `n * embedding_dim` numbers. By default
        every variable goes through the model on its own; `joint=True`
        (Chronos-2 and Chronos-3) lets them attend to each other, as when
        those models forecast several variables. Inputs must then have the
        same length, and `missing` is "error" or "mask".

        `variates=[96, 24]`: the variables have these lengths (sensors
        sampled at different rates), `96 + 24` values per input. On its own,
        each variable is embedded as a series of its length, with any model.
        With `joint=True` the variables are taken to cover the same span
        of time: each value of a shorter one is repeated up to the rate of
        the longest."""
        if missing not in ("error", "ffill", "mask"):
            raise ValueError('missing must be "error", "ffill" or "mask"')
        if not isinstance(variates, (int, np.integer)) or variates != 1 or joint:
            self._check_variates(variates, joint)
            x = np.asarray(x, dtype=np.float64)
            rows = x.reshape(-1, x.shape[-1])
            lengths = _lengths(variates, rows.shape[1])
            even, n = len(set(lengths)) == 1, len(lengths)
            if not joint and even:
                out = self.embed(rows.reshape(len(rows) * n, -1), missing)
            elif not joint:  # each variable as a series of its own length
                out = np.empty((len(rows), n, self.embedding_dim))
                for length, variables, columns in _by_length(lengths):
                    out[:, variables] = self.embed(rows[:, columns].reshape(-1, length), missing).reshape(len(rows), len(variables), -1)
            elif missing == "ffill":
                raise ValueError('joint encoding takes missing="error" or "mask": forward filling would give the variables different lengths')
            else:
                if missing == "error":
                    _check_finite(rows)
                rows = rows.reshape(len(rows) * n, -1) if even else _on_grid(rows, lengths)
                if missing == "mask":
                    rows = np.stack([_impute(row, "mask", self._masks()) for row in rows])
                out = self.native.embed(rows, missing == "mask", joint=n)
            out = out.reshape(-1, n * self.embedding_dim)
            return out[0] if x.ndim == 1 else out
        if missing == "mask":
            rows = [x] if np.ndim(x[0]) == 0 else list(x)
            rows = [_impute(np.asarray(row, dtype=np.float64), "mask", self._masks()) for row in rows]
            out = np.empty((len(rows), self.embedding_dim))
            for length in sorted({len(row) for row in rows}):
                index = [i for i, row in enumerate(rows) if len(row) == length]
                out[index] = self.native.embed(np.stack([rows[i] for i in index]), True)
            return out[0] if np.ndim(x[0]) == 0 else out
        if isinstance(x, np.ndarray) and x.dtype != object and missing == "error":
            x = np.ascontiguousarray(x, dtype=np.float64)
            if x.ndim == 1:
                return self.native.embed(x[None, :])[0]
            return self.native.embed(x)
        single = np.ndim(x[0]) == 0
        rows = [_impute(np.asarray(row, dtype=np.float64), missing, False) for row in ([x] if single else x)]
        out = np.empty((len(rows), self.embedding_dim))
        for length in sorted({len(row) for row in rows}):
            index = [i for i, row in enumerate(rows) if len(row) == length]
            out[index] = self.native.embed(np.stack([rows[i] for i in index]))
        return out[0] if single else out

    def forecast(self, context, prediction_length: int, num_samples: int = 20, seed: int = 1, missing: str = "error") -> np.ndarray:
        """Sample paths `(num_samples, prediction_length)` of what follows
        `context` (past values, oldest first). Only `context` is read.
        `missing`: see `forecast_quantiles`."""
        context = np.ascontiguousarray(context, dtype=np.float64)
        if context.ndim == 1:
            context = _impute(context, missing, self._masks())
        return self.native.forecast(context, prediction_length, num_samples, seed)

    def forecast_quantiles(self, context, prediction_length: int, quantile_levels=(0.1, 0.5, 0.9), num_samples: int = 20, seed: int = 1,
                           past_covariates=None, future_covariates=None, missing: str = "error") -> np.ndarray:
        """Quantiles `(len(quantile_levels), prediction_length)` of what
        follows `context`. Chronos-Bolt, Chronos-2 and Chronos-3 output them
        directly (levels within the range the model was trained on, 0.1 to 0.9
        for Bolt; `num_samples` and `seed` are not used); for Chronos-T5 they
        are the quantiles of `forecast`'s sample paths.

        Several variables (Chronos-2 and Chronos-3 only): a 2-D `context` of
        shape `(variates, length)` is one series with several variables,
        forecast jointly; the result is `(variates, levels, prediction_length)`.
        It is not a batch: to forecast independent series, call once per series.

        Covariates (Chronos-2 and Chronos-3 only): `past_covariates` is a
        dict name -> 1-D array with one value per time step of `context`;
        `future_covariates` is a dict with the values of some of those same
        names for the `prediction_length` steps to forecast (known in
        advance, such as the calendar). Everything is aligned by position:
        the last value of `context` and of each past covariate is the same
        time step, and the first value of each future covariate is the step
        after it. There are no timestamps.

        `missing`: "error" (default) raises on NaN; "mask" lets the model
        treat NaN as not observed (every architecture on the PyTorch backend);
        "ffill" replaces a NaN by the last observed value and cuts the values
        before the first observed one, on any backend. A context with no
        observed value raises."""
        levels = [float(q) for q in quantile_levels]
        if not levels or any(not 0 <= q <= 1 for q in levels):
            raise ValueError("quantile_levels must be numbers between 0 and 1")
        if "forecasting" not in self.capabilities:
            raise ValueError(f"{self!r} has no forecasting")
        context = np.ascontiguousarray(context, dtype=np.float64)
        joint = self.info["architecture"] in ("chronos-2", "chronos-3") and self.info["backend"] == "torch"
        if context.ndim not in (1, 2):
            raise ValueError("context must be a series or (variates, length)")
        if (context.ndim == 2 or past_covariates or future_covariates) and not joint:
            raise ValueError(f"several variables and covariates need Chronos-2 or Chronos-3 on the PyTorch backend; this model is {self.info['architecture']}")
        if future_covariates and not past_covariates:
            raise ValueError("future_covariates needs past_covariates with the same names")
        if past_covariates:
            if missing == "ffill":
                raise ValueError('missing="ffill" would cut the context but not its covariates: impute both first, or use "mask"')
            past_covariates = {name: np.asarray(values) for name, values in past_covariates.items()}
            future_covariates = {name: np.asarray(values) for name, values in (future_covariates or {}).items()}
            wrong = [name for name, values in past_covariates.items() if values.shape != (context.shape[-1],)]
            wrong += [name for name, values in future_covariates.items() if name not in past_covariates or values.shape != (prediction_length,)]
            if wrong:
                raise ValueError(
                    f"covariates {sorted(set(wrong))}: a past covariate needs one value per step of the context ({context.shape[-1]}), "
                    f"a future one prediction_length values ({prediction_length}) and a past covariate of the same name")
        context = _impute(context, missing, self._masks())
        if self.info["architecture"] != "chronos-t5":
            if joint:
                return self.native.forecast_quantiles(context, prediction_length, levels, past_covariates, future_covariates)
            return self.native.forecast_quantiles(context, prediction_length, levels)
        return np.quantile(self.native.forecast(context, prediction_length, num_samples, seed), levels, axis=0)

    def _masks(self) -> bool:
        """Whether the model handles NaN itself (the Chronos families on PyTorch)."""
        return self.info["backend"] == "torch" and self.info["architecture"].startswith("chronos")

    # Pickle stores where the model came from, not its weights.
    def __reduce__(self):
        if self._rebuild is not None:
            return (_call, self._rebuild)
        if self._load_args is None:
            raise TypeError("a model built with from_torch cannot be pickled: build it again and load the learner's weights")
        model_id, revision, sha256, cache_dir, backend, device = self._load_args
        args = (model_id, self.info["revision"] or revision, sha256 or self.info["sha256"], cache_dir, backend, device)
        return (_reload, args)

    def __repr__(self) -> str:
        return f"FoundationModel({self.info['id']!r}, backend={self.info['backend']!r}, device={self.info['device']!r})"


def _call(function, kwargs):
    return function(**kwargs)


def _reload(model_id, revision, sha256, cache_dir, backend, device):
    return FoundationModel.from_pretrained(
        model_id, revision=revision, sha256=sha256, cache_dir=cache_dir, backend=backend, device=device
    )


class OnlineTransferLearner:
    """A frozen encoder followed by an online FugaxML model.

        learner = OnlineTransferLearner(schema, encoder, NaiveBayes)

    `schema` describes the raw instances (for a time-series encoder each
    instance is a window of the series). `estimator` is a FugaxML classifier
    or regressor class, or any callable taking the schema of the embeddings.
    The object has `train`, `predict` and `predict_proba`, so
    `prequential_evaluation` takes it. Each instance is embedded once even
    when it is predicted and then learned.

    `normalize=True` scales each embedding to unit length. `missing` says
    what to do with NaN in an instance, as in `FoundationModel.embed`:
    "error" (default), "ffill" or "mask". `variates=n`: an instance holds
    `n` variables one after another; the estimator gets their embeddings
    side by side (`joint=True`: encoded together, Chronos-2 and Chronos-3).

    `statistics=k` (0: none): the models scale every series, so the level
    and the spread of the values do not reach the embedding. With `k`, each
    variable is cut into `k` pieces and the mean, the standard deviation,
    the minimum and the maximum of each piece go to the estimator next to
    the embedding (arXiv 2510.26777, which uses 8).
    """

    def __init__(self, schema: Schema, encoder: FoundationModel, estimator, normalize: bool = False, missing: str = "error",
                 variates=1, joint: bool = False, statistics: int = 0):
        if "embedding" not in encoder.capabilities:
            raise ValueError(f"{encoder!r} does not produce embeddings")
        if missing not in ("error", "ffill", "mask") or (missing == "mask" and not encoder._masks()):
            raise ValueError('missing must be "error", "ffill" or "mask" (the last one: Chronos models on the PyTorch backend)')
        self.missing = missing
        self.schema = schema
        self.encoder = encoder
        self.normalize = normalize
        encoder._check_variates(variates, joint)
        self.variates, self.joint = variates, joint
        lengths = _lengths(variates, schema.get_num_attributes())  # refuses a width that the variables do not add up to
        _check_statistics(statistics, lengths, missing)
        self.statistics = statistics
        names = [f"e{i}" for i in range(encoder.embedding_dim * len(lengths))] + [f"s{i}" for i in range(4 * statistics * len(lengths))]
        labels = None if schema.is_regression() else schema.get_label_values()
        self.embedding_schema = Schema(names, labels)
        self.estimator = estimator(self.embedding_schema)
        self._last = (None, None)

    def _embedded(self, instance: Instance) -> Instance:
        x, cached = self._last
        if x is None or not np.array_equal(x, instance.x, equal_nan=True):
            missing = getattr(self, "missing", "error")
            several = {"variates": self.variates, "joint": self.joint} if getattr(self, "variates", 1) != 1 else {}
            e = self.encoder.embed(instance.x, **several) if missing == "error" else self.encoder.embed(instance.x, missing=missing, **several)
            if self.normalize:
                e /= np.linalg.norm(e) or 1.0
            if getattr(self, "statistics", 0):
                x = np.asarray(instance.x, dtype=np.float64)
                e = np.concatenate([e, _statistics(x[None, :], _lengths(self.variates, len(x)), self.statistics)[0]])
            cached = e
            self._last = (np.array(instance.x, copy=True), cached)
        if isinstance(instance, LabeledInstance):
            return LabeledInstance(self.embedding_schema, cached, instance.y_index)
        if isinstance(instance, RegressionInstance):
            return RegressionInstance(self.embedding_schema, cached, instance.y_value)
        return Instance(self.embedding_schema, cached)

    def train(self, instance: Instance) -> None:
        """Train the estimator on the embedding of the instance, with the instance's target."""
        self.estimator.train(self._embedded(instance))

    def predict(self, instance: Instance):
        """The estimator's prediction for the embedding of the instance."""
        return self.estimator.predict(self._embedded(instance))

    def predict_proba(self, instance: Instance):
        """The estimator's `predict_proba` for the embedding of the instance."""
        return self.estimator.predict_proba(self._embedded(instance))

    def save(self, path) -> None:
        """Saves the learner: the online model in full, the encoder as its id,
        revision and weights hash (it is loaded again from the cache or Hub)."""
        import pickle

        from .._checkpoint import writing

        with writing(path) as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path) -> "OnlineTransferLearner":
        """Only load files you trust: pickle can run code."""
        import pickle

        with open(path, "rb") as f:
            return pickle.load(f)

    def __str__(self) -> str:
        return f"OnlineTransferLearner({self.encoder.info['id']} -> {self.estimator})"


from .tabular import OnlineInContextLearner  # noqa: E402


def __getattr__(name):
    # Loaded on first use: these need PyTorch, the rest of the module does not.
    if name in ("OnlineAdapterLearner", "DriftAwareFoundationLearner"):
        from . import continual

        return getattr(continual, name)
    if name in ("OnlineForecaster", "rolling_origin_evaluation"):
        from . import forecasting

        return getattr(forecasting, name)
    if name == "FoundationAutoML":
        from .automl import FoundationAutoML

        return FoundationAutoML
    if name in ("load_timesfm", "load_moment", "load_timestral", "load_text_encoder"):
        from . import loaders

        return getattr(loaders, name)
    if name == "LoRA":
        from .adapters import LoRA

        return LoRA
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
