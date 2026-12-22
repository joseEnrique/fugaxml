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
| `load_timestral` | yes | yes (frozen: its training loss is not published) | yes | `timestral`, from GitHub |
| `load_text_encoder` (four tested encoders) | yes, of token ids (`model.tokenize(texts)`); long texts in pieces | no | yes | `transformers` |
"""
from __future__ import annotations

import numpy as np

from . import FoundationModel

__all__ = ["load_timesfm", "load_moment", "load_timestral", "load_text_encoder", "PINNED"]

# Model id -> (commit that was tested, licence).
PINNED = {
    "google/timesfm-2.5-200m-transformers": ("5a9806b9b291fad9233b5249d88263f1846304d3", "Apache-2.0"),
    "AutonLab/MOMENT-1-small": ("411e288267f82cce86296dbe4d6c8bc533cc162f", "MIT"),
    "mistralai/Timestral-5M": ("bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f", "Modified MIT"),
    "mistralai/Timestral-28M": ("49b26409ac87b5935539a5d8ffe7f397b720db47", "Modified MIT"),
    "mistralai/Timestral-209M": ("9874d252ab0aae16f7f7c999f98f98d6ad7d8365", "Modified MIT"),
    "sentence-transformers/all-MiniLM-L6-v2": ("1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "Apache-2.0"),
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": ("e8f8c211226b894fcb81acc59f3b34ba3efd5f42", "Apache-2.0"),
    "BAAI/bge-small-en-v1.5": ("5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "MIT"),
    "intfloat/e5-small-v2": ("ffb93f3bd4047442299a41ebb6fa998a38507c52", "MIT"),
}
# Text encoders that are not used as the default is: (how a text becomes one vector, what is written before each text).
_TEXT = {"BAAI/bge-small-en-v1.5": ("cls", ""), "intfloat/e5-small-v2": ("mean", "query: ")}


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


def load_timestral(model_id: str = "mistralai/Timestral-5M", revision: str | None = None, device: str = "cpu") -> FoundationModel:
    """Timestral (Mistral AI; 5, 28, 123 and 209 M parameters), from its
    inference package (`pip install git+https://github.com/mistralai/timestral.git`,
    Apache-2.0). The weights have their own licence (Modified MIT: read it
    on the model's page before using them in a company).

    Embedding: the mean of the states of the context patches, one per 32
    values; a series is left-padded to a multiple of 32 and the padding is
    given to the model as missing. Forecasting: quantiles 0.01 to 0.99
    (levels in between are interpolated), any horizon; the package
    forecasts beyond 1,024 steps block by block. LoRA:
    `LoRA(target_modules=("wQKV", "wO"))` for a learner. An
    `OnlineForecaster` uses it frozen: the package has no training loss."""
    import torch
    from timestral import TimestralForecaster

    pinned = PINNED.get(model_id)
    revision = revision or (pinned[0] if pinned else None)
    forecaster = TimestralForecaster.from_pretrained(model_id, revision=revision, device=device)
    net, patch, trained = forecaster.model, forecaster.patch_size, np.array(forecaster.quantile_levels)

    def encode(x):
        values, mask = _left_pad(x, -(-x.shape[1] // patch) * patch)
        states = []  # the package has no call that returns the states: they are taken from the transformer as it forecasts one patch
        hook = net.transformer.register_forward_hook(lambda module, inputs, output: states.append(output))
        try:
            net.predict_block(values, mask, torch.arange(len(values), device=values.device), 1)
        finally:
            hook.remove()
        return states[0][:, :values.shape[1] // patch]  # the context patches; the last token is the forecast query

    def forecast(context, prediction_length, quantile_levels):
        if min(quantile_levels) < trained[0] or max(quantile_levels) > trained[-1]:
            raise ValueError(f"quantile levels must be within [{trained[0]}, {trained[-1]}]")
        full = forecaster.forecast(context.reshape(1, 1, -1), prediction_length=prediction_length).quantiles[0, 0]  # (steps, levels)
        full = full.double().cpu().numpy() if hasattr(full, "cpu") else np.asarray(full, dtype=np.float64)
        return np.stack([[np.interp(q, trained, step) for step in full] for q in quantile_levels])

    model = FoundationModel.from_torch(net, encode, embedding_dim=net.config.d_model, name=model_id, encoder=net.transformer, forecast=forecast)
    return _finish(model, load_timestral, model_id, revision, device, "timestral", context_length=net.config.context_length)


def load_text_encoder(model_id: str = "sentence-transformers/all-MiniLM-L6-v2", revision: str | None = None, device: str = "cpu",
                      chunks: int = 1, pooling: str | None = None) -> FoundationModel:
    """A text encoder from `transformers` (default: all-MiniLM-L6-v2, 23 M
    parameters, Apache-2.0, 384 numbers per text).

    An instance holds the token ids of a text, padded to a fixed length:
    `model.tokenize(texts, max_length=128)` returns that array, one row per
    text, and it is what a stream is made of. LoRA:
    `LoRA(target_modules=("query", "value"))`.

    Long texts: with `chunks=n` a text is cut into up to `n` pieces of
    `max_length` tokens instead of being cut at the first; a row holds the
    pieces one after another (`n * max_length` ids), each goes through the
    encoder and the embedding is their mean, weighted by their number of
    tokens. Time and memory grow with `n`.

    The embedding of a piece is the mean of the last states over its real
    tokens (`pooling="mean"`) or the state of its first token (`"cls"`);
    the default is what each tested model was trained with. Tested:
    all-MiniLM-L6-v2, paraphrase-multilingual-MiniLM-L12-v2 (50 languages),
    BAAI/bge-small-en-v1.5 and intfloat/e5-small-v2 (whose texts are
    prefixed with "query: ", as its authors ask). Other BERT-like models of
    `transformers` work if their pad token id is not a token of the text."""
    from transformers import AutoModel, AutoTokenizer

    if chunks < 1:
        raise ValueError("chunks must be at least 1")
    known_pooling, prefix = _TEXT.get(model_id, ("mean", ""))
    pooling = pooling or known_pooling
    if pooling not in ("mean", "cls"):
        raise ValueError('pooling must be "mean" or "cls"')
    pinned = PINNED.get(model_id)
    revision = revision or (pinned[0] if pinned else None)
    net = AutoModel.from_pretrained(model_id, revision=revision).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    pad = tokenizer.pad_token_id

    def encode(x):
        if x.shape[1] % chunks:
            raise ValueError(f"rows of {x.shape[1]} token ids cannot be split into {chunks} pieces; build them with model.tokenize")
        ids = x.long().reshape(len(x) * chunks, -1)
        real = (ids != pad).any(1)  # pieces past the end of a short text are not encoded
        ids = ids[real]
        ids = ids[:, :max(int((ids != pad).sum(1).max()), 1)] if len(ids) else ids  # drop the columns that are padding in every row
        mask = (ids != pad).to(x.dtype)
        pooled = x.new_zeros(len(real), net.config.hidden_size)
        if len(ids):
            states = net(input_ids=ids, attention_mask=mask.long()).last_hidden_state
            pooled[real] = states[:, 0] if pooling == "cls" else (states * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        weight = x.new_zeros(len(real))
        weight[real] = mask.sum(1) if pooling == "mean" else 1.0
        weight = weight.reshape(len(x), chunks, 1)
        return (pooled.reshape(len(x), chunks, -1) * weight).sum(1) / weight.sum(1).clamp(min=1)

    def tokenize(texts, max_length: int = 128) -> np.ndarray:
        """Token ids `(len(texts), chunks * max_length)`: each text cut into up to `chunks` pieces, padded."""
        out = np.full((len(texts), chunks, max_length), pad, dtype=np.float64)
        encoded = tokenizer([prefix + text for text in texts], padding="max_length", truncation=True, max_length=max_length,
                            return_overflowing_tokens=chunks > 1)
        counts = np.zeros(len(out), dtype=int)
        for position, ids in enumerate(encoded["input_ids"]):
            row = encoded["overflow_to_sample_mapping"][position] if chunks > 1 else position
            if counts[row] < chunks:
                out[row, counts[row]] = ids
                counts[row] += 1
        return out.reshape(len(out), -1)

    model = FoundationModel.from_torch(net, encode, embedding_dim=net.config.hidden_size, name=model_id)
    model.tokenize = tokenize
    model = _finish(model, load_text_encoder, model_id, revision, device, "text-encoder", context_length=net.config.max_position_embeddings,
                    chunks=chunks, pooling=pooling)
    model._rebuild[1].update(chunks=chunks, pooling=pooling)
    return model
