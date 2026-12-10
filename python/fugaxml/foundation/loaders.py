"""Ready-made loaders for PyTorch models of other libraries, built on
`FoundationModel.from_torch` (docs/foundation-custom-models.md).

Each loader pins a revision, records how to load the model again (so the
model can be pickled and a learner's checkpoint can rebuild it) and declares
what the model can do in `capabilities`. What is particular to an
architecture (input length, padding, which output is the embedding) lives
here and nowhere else.

| loader | embedding | forecasting | adaptation (LoRA) | needs |
|---|---|---|---|---|
| `load_timesfm` | yes | yes, and its adaptation | yes | `transformers` |
| `load_moment` | yes | no (its forecasting head is not pretrained) | yes | `momentfm` |
| `load_text_encoder` | yes, of token ids (`model.tokenize(texts)`) | no | yes | `transformers` |
"""
from __future__ import annotations

import numpy as np

from . import FoundationModel

__all__ = ["load_timesfm", "load_moment", "load_text_encoder", "PINNED"]

# Model id -> (commit that was tested, licence).
PINNED = {
    "google/timesfm-2.5-200m-transformers": ("5a9806b9b291fad9233b5249d88263f1846304d3", "Apache-2.0"),
    "AutonLab/MOMENT-1-small": ("411e288267f82cce86296dbe4d6c8bc533cc162f", "MIT"),
    "sentence-transformers/all-MiniLM-L6-v2": ("1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "Apache-2.0"),
}


def _left_pad(x, length: int):
    """The last `length` values, zero-padded on the left; the mask marks the real ones."""
    import torch

    rows, n = x.shape
    out = torch.zeros(rows, length, dtype=x.dtype, device=x.device)
    mask = torch.zeros(rows, length, dtype=torch.bool, device=x.device)
    out[:, -n:], mask[:, -n:] = x[:, -length:], True
    return out, mask


def _finish(model: FoundationModel, loader, model_id: str, revision, device: str, architecture: str, **info) -> FoundationModel:
    pinned = PINNED.get(model_id)
    described = {"id": model_id, "revision": revision, "architecture": architecture,
                 "license": pinned[1] if pinned and revision == pinned[0] else None, **info}
    model.native._info.update(described)
    model.info.update(described)
    model._rebuild = (loader, {"model_id": model_id, "revision": revision, "device": device})
    return model


def load_timesfm(model_id: str = "google/timesfm-2.5-200m-transformers", revision: str | None = None, device: str = "cpu") -> FoundationModel:
    """TimesFM 2.5 (Google, 199 M parameters, Apache-2.0), from `transformers`.

    Embedding: the mean of the decoder's states, one per patch of 32 values
    (1,280 numbers); a series is left-padded to a multiple of 32, so at most
    its first patch holds padding. Forecasting: up to 128 steps, quantiles
    0.1 to 0.9 (other levels inside that range are interpolated). LoRA:
    `LoRA(target_modules=("q_proj", "v_proj"))`, for a learner and for an
    `OnlineForecaster`, which trains it on the model's own loss. It does
    not accept NaN."""
    import torch
    from transformers import TimesFm2_5ModelForPrediction

    pinned = PINNED.get(model_id)
    revision = revision or (pinned[0] if pinned else None)
    net = TimesFm2_5ModelForPrediction.from_pretrained(model_id, revision=revision).to(device)
    patch, trained = net.config.patch_length, np.array(net.config.quantiles)

    def encode(x):
        values, mask = _left_pad(x, -(-x.shape[1] // patch) * patch)
        return net.model(past_values=values, past_values_padding=(~mask).long()).last_hidden_state

    def forecast(context, prediction_length, quantile_levels):
        if prediction_length > net.config.horizon_length or min(quantile_levels) < trained[0] or max(quantile_levels) > trained[-1]:
            raise ValueError(f"prediction_length must be at most {net.config.horizon_length} and quantile levels within [{trained[0]}, {trained[-1]}]")
        # (steps, 1 + levels): the first column is the mean, the others the trained quantiles.
        full = net(past_values=[context]).full_predictions[0, :prediction_length, 1:].double().cpu().numpy()
        return np.stack([[np.interp(q, trained, step) for step in full] for q in quantile_levels])

    def forecast_loss(contexts, targets):  # the model's own loss: squared error of the mean plus the quantile loss, on scaled values
        return net(past_values=contexts, future_values=targets).loss

    model = FoundationModel.from_torch(net, encode, embedding_dim=net.config.hidden_size, name=model_id, encoder=net.model, forecast=forecast,
                                       forecast_loss=forecast_loss)
    return _finish(model, load_timesfm, model_id, revision, device, "timesfm-2.5",
                   context_length=net.config.context_length, prediction_length=net.config.horizon_length)


def load_moment(model_id: str = "AutonLab/MOMENT-1-small", revision: str | None = None, device: str = "cpu") -> FoundationModel:
    """MOMENT (Auton Lab, MIT; the small one has 35 M parameters), from the
    `momentfm` package (`pip install --no-deps momentfm`: it pins old
    versions of its dependencies).

    Embedding only: the model reads exactly 512 values with a mask (shorter
    series are left-padded, longer ones keep their last 512) and returns the
    mean of its patch states over the patches that hold real values. Its
    forecasting head is not pretrained, so no forecast is offered. LoRA:
    the default `LoRA()` names (it is built on T5)."""
    from momentfm import MOMENTPipeline

    pinned = PINNED.get(model_id)
    revision = revision or (pinned[0] if pinned else None)
    net = MOMENTPipeline.from_pretrained(model_id, revision=revision, model_kwargs={"task_name": "embedding"})
    net.init()
    net.to(device)

    def encode(x):
        values, mask = _left_pad(x, 512)
        return net(x_enc=values.unsqueeze(1), input_mask=mask.long()).embeddings

    model = FoundationModel.from_torch(net, encode, embedding_dim=net.config.d_model, name=model_id)
    return _finish(model, load_moment, model_id, revision, device, "moment", context_length=512)


def load_text_encoder(model_id: str = "sentence-transformers/all-MiniLM-L6-v2", revision: str | None = None, device: str = "cpu") -> FoundationModel:
    """A text encoder from `transformers` (default: all-MiniLM-L6-v2, 23 M
    parameters, Apache-2.0, 384 numbers per text).

    An instance holds the token ids of a text, padded to a fixed length:
    `model.tokenize(texts, max_length=128)` returns that array, one row per
    text, and it is what a stream is made of. The embedding is the mean of
    the last states over the real tokens, as the model was trained to be
    used. LoRA: `LoRA(target_modules=("query", "value"))`. Other BERT-like
    models of `transformers` work if their pad token id is not a token of
    the text; only the default was tested."""
    from transformers import AutoModel, AutoTokenizer

    pinned = PINNED.get(model_id)
    revision = revision or (pinned[0] if pinned else None)
    net = AutoModel.from_pretrained(model_id, revision=revision).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    pad = tokenizer.pad_token_id

    def encode(x):
        ids = x.long()
        ids = ids[:, :max(int((ids != pad).sum(1).max()), 1)]  # drop the columns that are padding in every row
        mask = (ids != pad).to(x.dtype)
        states = net(input_ids=ids, attention_mask=mask.long()).last_hidden_state
        return (states * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)

    def tokenize(texts, max_length: int = 128) -> np.ndarray:
        """Token ids `(len(texts), max_length)`, truncated and padded."""
        return np.asarray(tokenizer(list(texts), padding="max_length", truncation=True, max_length=max_length)["input_ids"], dtype=np.float64)

    model = FoundationModel.from_torch(net, encode, embedding_dim=net.config.hidden_size, name=model_id)
    model.tokenize = tokenize
    return _finish(model, load_text_encoder, model_id, revision, device, "text-encoder", context_length=net.config.max_position_embeddings)
