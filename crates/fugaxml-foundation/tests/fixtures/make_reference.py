"""Writes the reference values the Rust tests compare against.

Uses the official implementation (`pip install chronos-forecasting`):

    python make_reference.py

- tiny-chronos/: a randomly initialised Chronos-format T5 small enough to
  commit, so the default tests need no download.
- tiny-chronos-bolt/, tiny-chronos-2/, tiny-chronos-3/: the same for the
  other families (Python tests, torch backend).
- tiny-chronos.json, chronos-t5-tiny.json: tokens, scale, embeddings and
  next-token logits of the reference for one fixed series.
"""
import json
import math
import os

import torch
from chronos import ChronosPipeline
from transformers import T5Config, T5ForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = "29d808298f1a62493e7b9a5e08529d0d930fa189"
SERIES = [10 + 0.05 * t + 3 * math.sin(t / 4) + (t % 7 == 0) for t in range(80)]


def make_tiny(path):
    torch.manual_seed(7)
    config = T5Config(
        vocab_size=64, d_model=16, d_kv=4, d_ff=32, num_layers=2, num_decoder_layers=2, num_heads=4,
        relative_attention_num_buckets=8, relative_attention_max_distance=20, initializer_factor=1.0,
        pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
    )
    T5ForConditionalGeneration(config).save_pretrained(path)
    file = os.path.join(path, "config.json")
    data = json.load(open(file))
    data["chronos_config"] = {
        "tokenizer_class": "MeanScaleUniformBins",
        "tokenizer_kwargs": {"low_limit": -5.0, "high_limit": 5.0},
        "n_tokens": 64, "n_special_tokens": 2, "pad_token_id": 0, "eos_token_id": 1, "use_eos_token": True,
        "model_type": "seq2seq", "context_length": 48, "prediction_length": 8, "num_samples": 5,
        "temperature": 1.0, "top_k": 10, "top_p": 1.0,
    }
    json.dump(data, open(file, "w"), indent=1)
    for extra in ("generation_config.json",):
        if os.path.exists(os.path.join(path, extra)):
            os.remove(os.path.join(path, extra))


def make_tiny_bolt(path):
    """A random Chronos-Bolt for the Python tests (torch backend only)."""
    from chronos.chronos_bolt import ChronosBoltModelForForecasting

    torch.manual_seed(7)
    config = T5Config(
        vocab_size=2, d_model=16, d_kv=4, d_ff=32, num_layers=2, num_decoder_layers=2, num_heads=4,
        relative_attention_num_buckets=8, relative_attention_max_distance=20, initializer_factor=1.0,
        pad_token_id=0, eos_token_id=1, decoder_start_token_id=0, reg_token_id=1,
        chronos_pipeline_class="ChronosBoltPipeline",
        chronos_config={
            "context_length": 48, "input_patch_size": 4, "input_patch_stride": 4, "prediction_length": 8,
            "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "use_reg_token": True,
        },
    )
    ChronosBoltModelForForecasting(config).save_pretrained(path)
    extra = os.path.join(path, "generation_config.json")
    if os.path.exists(extra):
        os.remove(extra)


def make_tiny_patch_model(path, source, module, **overrides):
    """A random Chronos-2 or Chronos-3 (Python tests, torch backend): the
    configuration of the pretrained `source`, shrunk."""
    import chronos

    torch.manual_seed(7)
    config = chronos.BaseChronosPipeline.from_pretrained(source).model.config
    config.update({"d_model": 16, "d_kv": 4, "d_ff": 32, "num_layers": 2, "num_heads": 4, **overrides})
    config.chronos_config.update({
        "context_length": 48, "input_patch_size": 4, "input_patch_stride": 4, "output_patch_size": 4,
        "max_output_patches": 2, "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    })
    getattr(chronos, module)(config).float().save_pretrained(path)


def reference(source, out, **kwargs):
    pipe = ChronosPipeline.from_pretrained(source, **kwargs)
    series = torch.tensor(SERIES, dtype=torch.float32)
    context = series[-pipe.model.config.context_length:]
    ids, mask, scale = pipe.tokenizer.context_input_transform(context.unsqueeze(0))
    embeddings, _ = pipe.embed(series)
    t5 = pipe.model.model
    prefix, logits = [], []
    with torch.no_grad():
        for _ in range(4):
            decoder = torch.tensor([[t5.config.decoder_start_token_id] + prefix])
            step = t5(input_ids=ids, attention_mask=mask, decoder_input_ids=decoder).logits[0, -1]
            logits.append(step)
            prefix.append(int(step.argmax()))
    picks = list(range(0, t5.config.vocab_size, max(1, t5.config.vocab_size // 32)))
    json.dump({
        "series": SERIES,
        "token_ids": ids[0].tolist(),
        "scale": float(scale[0]),
        "n_parameters": sum(p.numel() for p in t5.parameters()),
        "pooled_embedding": embeddings[0].mean(0).tolist(),
        "first_token_embedding": embeddings[0, 0].tolist(),
        "greedy_tokens": prefix,
        "logit_indices": picks,
        "logits_step0": logits[0][picks].tolist(),
        "logits_step3": logits[3][picks].tolist(),
    }, open(os.path.join(HERE, out), "w"))


make_tiny(os.path.join(HERE, "tiny-chronos"))
make_tiny_bolt(os.path.join(HERE, "tiny-chronos-bolt"))
make_tiny_patch_model(os.path.join(HERE, "tiny-chronos-2"), "autogluon/chronos-2-small", "Chronos2Model", initializer_factor=1.0)
make_tiny_patch_model(os.path.join(HERE, "tiny-chronos-3"), "amazon/chronos-3-tiny", "Chronos3Model")
reference(os.path.join(HERE, "tiny-chronos"), "tiny-chronos.json")
reference("amazon/chronos-t5-tiny", "chronos-t5-tiny.json", revision=REVISION)
