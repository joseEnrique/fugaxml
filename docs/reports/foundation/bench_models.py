"""Every supported model on the same footing (table in docs/foundation.md):

    python docs/reports/foundation/bench_models.py [model id ...]   # writes results_models.json
    DEVICE=cuda python docs/reports/foundation/bench_models.py      # writes results_models_cuda.json

Torch backend, CPU, 4 threads, the synthetic streams of bench.py (3,000
windows of 64 values, seed 1), one run. Per model: the embedding against the
official `embed` of chronos-forecasting, latency, prequential accuracy of the
frozen encoder with an Adaptive Random Forest, and of drift-aware LoRA
adaptation (default learning rates) on the abrupt stream. On a GPU, also the
embedding against the CPU's. Downloads about 1.6 GB the first time.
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
from fugaxml.foundation import _PINNED, DriftAwareFoundationLearner, FoundationModel, LoRA  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

torch.set_num_threads(4)
DEVICE = os.environ.get("DEVICE", "cpu")
PATH = os.path.join(HERE, "results_models.json" if DEVICE == "cpu" else f"results_models_{DEVICE.replace(':', '')}.json")
out = json.load(open(PATH)) if os.path.exists(PATH) else {}

for model_id in sys.argv[1:] or list(_PINNED):
    encoder = FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE)
    info = encoder.info
    row = out[model_id] = {k: info[k] for k in ("architecture", "revision", "n_parameters", "embedding_dim", "context_length", "prediction_length")}

    X, y, changes = make_stream("abrupt", seed=1)
    official = encoder.native._pipe.embed([torch.tensor(row, dtype=torch.float32) for row in X[:32]])[0]
    official = np.stack([e.reshape(-1, e.shape[-1]).mean(0).double().numpy() for e in official])
    row["max_diff_from_official_embed"] = float(np.abs(encoder.embed(X[:32]) - official).max())
    if DEVICE != "cpu":
        cpu = FoundationModel.from_pretrained(model_id, backend="torch").embed(X[:32])
        row["max_diff_from_cpu_embed"] = float(np.abs(encoder.embed(X[:32]) - cpu).max())
        row["mean_abs_embedding"] = float(np.abs(cpu).mean())

    row["accuracy_frozen_arf"] = {}
    for drift in ("abrupt", "gradual", "recurring", "incremental"):
        X, y, changes = make_stream(drift, seed=1)
        start = time.perf_counter()
        E = encoder.embed(X)
        row["batched_embed_ms"] = 1e3 * (time.perf_counter() - start) / len(X)
        row["accuracy_frozen_arf"][drift] = score(online(E, y, AdaptiveRandomForestClassifier, ensemble_size=10)[0], y, changes)["accuracy"]
    row["single_embed_ms"] = latency(encoder, X)["median_ms"]

    ramp = encoder.forecast_quantiles(50.0 + np.arange(100), 12)
    row["ramp_median_forecast"] = ramp[1].round(1).tolist()

    X, y, changes = make_stream("abrupt", seed=1)
    learner = DriftAwareFoundationLearner(
        NumpyStream(X, y).get_schema(), FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE), ADWIN(), "continuous",
        adapter=LoRA(rank=8, alpha=16))  # default learning rates
    hits, seconds = bench_adapt.prequential(learner, X, y)
    row["drift_aware_lora_abrupt"] = bench_adapt.row(learner, hits, seconds, changes)
    print(model_id, json.dumps({k: v for k, v in row.items() if k != "revision"}, default=float), flush=True)
    json.dump(out, open(PATH, "w"), indent=1, default=float)
