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
Supported and tested (time series): `amazon/chronos-t5-tiny` on both backends
and `amazon/chronos-bolt-tiny` on `torch`.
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

__all__ = ["FoundationModel", "OnlineTransferLearner", "OnlineAdapterLearner", "DriftAwareFoundationLearner", "LoRA"]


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


# Commit and licence of each tested model. Chronos-T5 has the same pin in
# KNOWN_MODELS (registry.rs); Chronos-Bolt runs on the torch backend only.
_PINNED = {
    "amazon/chronos-t5-tiny": ("29d808298f1a62493e7b9a5e08529d0d930fa189", "Apache-2.0"),
    "amazon/chronos-bolt-tiny": ("a0e552de83495b5c28c14c71c374f3e33280b340", "Apache-2.0"),
}


def _check_finite(x: np.ndarray) -> None:
    bad = np.flatnonzero(~np.isfinite(x).all(axis=-1).reshape(-1))
    if x.shape[-1] == 0 or len(bad):
        raise ValueError(f"row {bad[0] if len(bad) else 0}: series is empty or has NaN or infinite values; impute them first")


class _TorchChronos:
    """The official PyTorch implementation behind the methods of the native model."""

    def __init__(self, model_id, revision, cache_dir, offline, device):
        import torch
        from chronos import BaseChronosPipeline, ChronosBoltPipeline, ChronosPipeline

        pinned = _PINNED.get(model_id)
        revision = revision or (pinned[0] if pinned else None)
        kwargs = {} if cache_dir is None else {"cache_dir": cache_dir}
        self._torch = torch
        # The base class reads the architecture from config.json.
        self._pipe = BaseChronosPipeline.from_pretrained(
            model_id, revision=revision, device_map=device, local_files_only=offline, **kwargs
        )
        if not isinstance(self._pipe, (ChronosPipeline, ChronosBoltPipeline)):
            raise ValueError(f"{model_id}: {type(self._pipe).__name__} is not supported (Chronos-T5 and Chronos-Bolt are)")
        self.bolt = isinstance(self._pipe, ChronosBoltPipeline)
        # `module` holds every pretrained weight; `encoder` is its T5 encoder stack.
        self.module = t5 = self._pipe.model if self.bolt else self._pipe.model.model
        self.encoder, self.device = t5.encoder, self._pipe.model.device
        self._info = {
            "id": model_id,
            "revision": revision,
            "architecture": "chronos-bolt" if self.bolt else "chronos-t5",
            "license": pinned[1] if pinned and revision == pinned[0] else None,
            "sha256": None,
            "n_parameters": sum(p.numel() for p in t5.parameters()),
            "embedding_dim": t5.config.d_model,
            "context_length": self._pipe.model_context_length,
            "prediction_length": self._pipe.model_prediction_length,
            "backend": "torch",
            "device": str(device),
            "capabilities": ["embedding", "forecasting"],
        }

    def info(self) -> dict:
        return dict(self._info)

    def embed(self, x: np.ndarray) -> np.ndarray:
        _check_finite(x)
        out = np.empty((len(x), self._info["embedding_dim"]))
        # Rows have the same length, so a batch needs no padding and equals row by row.
        for start in range(0, len(x), 64):
            states, _ = self._pipe.embed(self._torch.tensor(x[start:start + 64], dtype=self._torch.float32))
            out[start:start + 64] = states.mean(dim=1).double().cpu().numpy()
        return out

    def states(self, x):
        """Encoder output `(rows, positions, embedding_dim)` for a float32
        tensor of series; gradients follow the caller's mode. Chronos-T5 has
        one position per value plus the end token, Chronos-Bolt one per patch
        plus its [REG] token."""
        if self.bolt:
            return self._pipe.model.encode(context=x.to(self.device))[0]
        ids, mask, _ = self._pipe.tokenizer.context_input_transform(x)
        return self.encoder(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).last_hidden_state

    def forecast_quantiles(self, context: np.ndarray, horizon: int, levels: list) -> np.ndarray:
        """Chronos-Bolt only: it predicts quantiles directly, with no sampling."""
        _check_finite(context)
        trained = self._pipe.quantiles
        if not 1 <= horizon <= self._info["prediction_length"] or any(not trained[0] <= q <= trained[-1] for q in levels):
            raise ValueError(
                f"prediction_length must be between 1 and {self._info['prediction_length']} "
                f"and quantile levels within [{trained[0]}, {trained[-1]}]"
            )
        series = self._torch.tensor(context, dtype=self._torch.float32)
        quantiles, _ = self._pipe.predict_quantiles(series, horizon, quantile_levels=levels)
        return quantiles[0].T.double().cpu().numpy()

    def forecast(self, context: np.ndarray, horizon: int, n_samples: int, seed: int) -> np.ndarray:
        if self.bolt:
            raise ValueError("Chronos-Bolt predicts quantiles, not sample paths: use forecast_quantiles")
        _check_finite(context)
        if horizon < 1 or n_samples < 1:
            raise ValueError("prediction_length and num_samples must be at least 1")
        self._torch.manual_seed(seed)  # sets PyTorch's global generator
        paths = self._pipe.predict(self._torch.tensor(context, dtype=self._torch.float32), horizon, num_samples=n_samples)
        return paths[0].double().cpu().numpy()


class FoundationModel:
    """A pretrained model. Build it with `from_pretrained`."""

    def __init__(self, native, load_args: tuple):
        self.native = native
        self._load_args = load_args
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

    @property
    def capabilities(self) -> list[str]:
        return list(self.info["capabilities"])

    @property
    def embedding_dim(self) -> int:
        return self.info["embedding_dim"]

    def embed(self, x) -> np.ndarray:
        """Embedding of one input (1-D, returns `(embedding_dim,)`) or of each
        row (2-D, returns `(rows, embedding_dim)`). Deterministic, and each
        row is embedded on its own, so embedding a whole stream in one call
        gives exactly what embedding it instance by instance gives."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.ndim == 1:
            return self.native.embed(x[None, :])[0]
        return self.native.embed(x)

    def forecast(self, context, prediction_length: int, num_samples: int = 20, seed: int = 1) -> np.ndarray:
        """Sample paths `(num_samples, prediction_length)` of what follows
        `context` (past values, oldest first). Only `context` is read."""
        context = np.ascontiguousarray(context, dtype=np.float64)
        return self.native.forecast(context, prediction_length, num_samples, seed)

    def forecast_quantiles(self, context, prediction_length: int, quantile_levels=(0.1, 0.5, 0.9), num_samples: int = 20, seed: int = 1) -> np.ndarray:
        """Quantiles `(len(quantile_levels), prediction_length)` of what
        follows `context`. Chronos-Bolt outputs them directly (levels within
        0.1 and 0.9; `num_samples` and `seed` are not used); for Chronos-T5
        they are the quantiles of `forecast`'s sample paths."""
        levels = [float(q) for q in quantile_levels]
        if not levels or any(not 0 <= q <= 1 for q in levels):
            raise ValueError("quantile_levels must be numbers between 0 and 1")
        if self.info["architecture"] == "chronos-bolt":
            context = np.ascontiguousarray(context, dtype=np.float64)
            return self.native.forecast_quantiles(context, prediction_length, levels)
        return np.quantile(self.forecast(context, prediction_length, num_samples, seed), levels, axis=0)

    # Pickle stores where the model came from, not its weights.
    def __reduce__(self):
        model_id, revision, sha256, cache_dir, backend, device = self._load_args
        args = (model_id, self.info["revision"] or revision, sha256 or self.info["sha256"], cache_dir, backend, device)
        return (_reload, args)

    def __repr__(self) -> str:
        return f"FoundationModel({self.info['id']!r}, backend={self.info['backend']!r}, device={self.info['device']!r})"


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

    `normalize=True` scales each embedding to unit length.
    """

    def __init__(self, schema: Schema, encoder: FoundationModel, estimator, normalize: bool = False):
        if "embedding" not in encoder.capabilities:
            raise ValueError(f"{encoder!r} does not produce embeddings")
        self.schema = schema
        self.encoder = encoder
        self.normalize = normalize
        names = [f"e{i}" for i in range(encoder.embedding_dim)]
        labels = None if schema.is_regression() else schema.get_label_values()
        self.embedding_schema = Schema(names, labels)
        self.estimator = estimator(self.embedding_schema)
        self._last = (None, None)

    def _embedded(self, instance: Instance) -> Instance:
        x, cached = self._last
        if x is None or not np.array_equal(x, instance.x, equal_nan=True):
            e = self.encoder.embed(instance.x)
            if self.normalize:
                e /= np.linalg.norm(e) or 1.0
            cached = e
            self._last = (np.array(instance.x, copy=True), cached)
        if isinstance(instance, LabeledInstance):
            return LabeledInstance(self.embedding_schema, cached, instance.y_index)
        if isinstance(instance, RegressionInstance):
            return RegressionInstance(self.embedding_schema, cached, instance.y_value)
        return Instance(self.embedding_schema, cached)

    def train(self, instance: Instance) -> None:
        self.estimator.train(self._embedded(instance))

    def predict(self, instance: Instance):
        return self.estimator.predict(self._embedded(instance))

    def predict_proba(self, instance: Instance):
        return self.estimator.predict_proba(self._embedded(instance))

    def save(self, path) -> None:
        """Saves the learner: the online model in full, the encoder as its id,
        revision and weights hash (it is loaded again from the cache or Hub)."""
        import pickle

        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path) -> "OnlineTransferLearner":
        """Only load files you trust: pickle can run code."""
        import pickle

        with open(path, "rb") as f:
            return pickle.load(f)

    def __str__(self) -> str:
        return f"OnlineTransferLearner({self.encoder.info['id']} -> {self.estimator})"


def __getattr__(name):
    # Loaded on first use: these need PyTorch, the rest of the module does not.
    if name in ("OnlineAdapterLearner", "DriftAwareFoundationLearner"):
        from . import continual

        return getattr(continual, name)
    if name == "LoRA":
        from .adapters import LoRA

        return LoRA
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
