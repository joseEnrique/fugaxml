"""Pretrained models of other libraries through `FoundationModel.from_torch`:

    DEVICE=cuda python docs/reports/foundation/bench_external.py [name ...]   # writes results_external.json

PatchTST (IBM Granite) and TimesFM 2.5 (Google) come with `transformers`;
MOMENT needs `pip install --no-deps momentfm`. Same streams and measures as
bench_models.py (3,000 windows of 64 values, seed 1, one run). The point is
that the learners run unchanged on models this package has no loader for; no
setting was tuned for any of them.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_adapt  # noqa: E402
from bench import latency, make_stream, online, score  # noqa: E402

from fugaxml.classifier import AdaptiveRandomForestClassifier  # noqa: E402
from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

DEVICE = os.environ.get("DEVICE", "cpu")
PATH = os.path.join(HERE, "results_external.json")


def left_pad(x, length):
    """The last `length` values, zero-padded on the left; the mask marks the real ones."""
    rows, n = x.shape
    out = torch.zeros(rows, length, dtype=x.dtype, device=x.device)
    mask = torch.zeros(rows, length, dtype=torch.bool, device=x.device)
    out[:, -n:], mask[:, -n:] = x[:, -length:], True
    return out, mask


def patchtst():
    """Trained on 7 channels that it treats independently: the series goes in every channel, one is read."""
    from transformers import AutoModel

    net = AutoModel.from_pretrained("ibm-granite/granite-timeseries-patchtst").to(DEVICE)

    def encode(x):
        values, mask = left_pad(x, 512)
        out = net(past_values=values.unsqueeze(-1).repeat(1, 1, 7), past_observed_mask=mask.unsqueeze(-1).repeat(1, 1, 7))
        return out.last_hidden_state[:, 0]

    return net, encode, 128, ("q_proj", "v_proj")


def timesfm():
    """Reads patches of 32 values: the series is left-padded to a multiple of 32."""
    from transformers import AutoModel

    net = AutoModel.from_pretrained("google/timesfm-2.5-200m-transformers").to(DEVICE)

    def encode(x):
        values, mask = left_pad(x, -(-x.shape[1] // 32) * 32)
        return net(past_values=values, past_values_padding=(~mask).long()).last_hidden_state

    return net, encode, 1280, ("q_proj", "v_proj")


def moment():
    """Reads exactly 512 values with a mask."""
    from momentfm import MOMENTPipeline

    net = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small", model_kwargs={"task_name": "embedding"})
    net.init()
    net.to(DEVICE)

    def encode(x):
        values, mask = left_pad(x, 512)
        return net(x_enc=values.unsqueeze(1), input_mask=mask.long()).embeddings

    return net, encode, 512, ("q", "v")


MODELS = {"PatchTST (ibm-granite/granite-timeseries-patchtst)": patchtst, "TimesFM 2.5 (google/timesfm-2.5-200m-transformers)": timesfm,
          "MOMENT small (AutonLab/MOMENT-1-small)": moment}
out = json.load(open(PATH)) if os.path.exists(PATH) else {}

for name, build in MODELS.items():
    if sys.argv[1:] and not any(a.lower() in name.lower() for a in sys.argv[1:]):
        continue

    def model():
        net, encode, dim, _ = build()
        return FoundationModel.from_torch(net, encode, embedding_dim=dim, name=name)

    targets = build()[3]
    encoder = model()
    row = out[name] = {"device": DEVICE, "n_parameters": encoder.info["n_parameters"], "embedding_dim": encoder.embedding_dim}
    X, y, changes = make_stream("abrupt", seed=1)
    row["row_against_batch"] = float(np.abs(encoder.embed(X[:16]) - np.stack([encoder.embed(r) for r in X[:16]])).max())
    row["mean_abs_embedding"] = float(np.abs(encoder.embed(X[:16])).mean())

    row["accuracy_frozen_arf"] = {}
    for drift in ("abrupt", "gradual", "recurring", "incremental"):
        X, y, changes = make_stream(drift, seed=1)
        start = time.perf_counter()
        E = encoder.embed(X)
        row["batched_embed_ms"] = 1e3 * (time.perf_counter() - start) / len(X)
        row["accuracy_frozen_arf"][drift] = score(online(E, y, AdaptiveRandomForestClassifier, ensemble_size=10)[0], y, changes)["accuracy"]
    row["single_embed_ms"] = latency(encoder, X)["median_ms"]

    X, y, changes = make_stream("abrupt", seed=1)
    schema = NumpyStream(X, y).get_schema()
    for label, make in [
        ("head", lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=0)),
        ("drift_aware_head", lambda: DriftAwareFoundationLearner(schema, model(), ADWIN(), "continuous")),
        ("drift_aware_lora", lambda: DriftAwareFoundationLearner(schema, model(), ADWIN(), "continuous", adapter=LoRA(rank=8, alpha=16, target_modules=targets))),
    ]:
        learner = make()
        hits, seconds = bench_adapt.prequential(learner, X, y)
        row[label] = bench_adapt.row(learner, hits, seconds, changes)
        row[label]["head_learning_rate"] = learner.telemetry["head_learning_rate"]
        if learner._lora:  # did the adapters receive gradients?
            row[label]["adapters"] = len(learner._lora)
            row[label]["adapters_trained"] = sum(bool(m.lora_b.abs().sum() > 0) for m in learner._lora)
    print(name, json.dumps(row, default=float), flush=True)
    json.dump(out, open(PATH, "w"), indent=1, default=float)
