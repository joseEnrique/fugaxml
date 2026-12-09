"""Chronos-Bolt against Chronos-T5 as frozen encoders, on the streams of bench.py:

    python docs/reports/foundation/bench_bolt.py     # writes results_bolt.json

Torch backend, 4 threads. Accuracy is prequential; latency is one window per call.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench import latency, make_stream, online, score  # noqa: E402

from fugaxml.classifier import AdaptiveRandomForestClassifier, NaiveBayes  # noqa: E402
from fugaxml.foundation import FoundationModel  # noqa: E402

torch.set_num_threads(4)
out = {}
for model_id in ("amazon/chronos-t5-tiny", "amazon/chronos-bolt-tiny"):
    encoder = FoundationModel.from_pretrained(model_id, backend="torch")
    row = out[model_id] = {"n_parameters": encoder.info["n_parameters"], "streams": {}}
    for drift in ("abrupt", "gradual", "recurring", "incremental"):
        X, y, changes = make_stream(drift, seed=1)
        start = time.perf_counter()
        E = encoder.embed(X)
        row["batched_embed_ms"] = 1e3 * (time.perf_counter() - start) / len(X)
        row["streams"][drift] = {
            "NaiveBayes": score(online(E, y, NaiveBayes)[0], y, changes),
            "AdaptiveRandomForest": score(online(E, y, AdaptiveRandomForestClassifier, ensemble_size=10)[0], y, changes),
        }
    row["single_embed"] = latency(encoder, X)
    print(model_id, f"single {row['single_embed']['median_ms']:.1f} ms, batched {row['batched_embed_ms']:.2f} ms",
          {d: {k: round(v["accuracy"], 1) for k, v in r.items()} for d, r in row["streams"].items()}, flush=True)
json.dump(out, open(os.path.join(HERE, "results_bolt.json"), "w"), indent=1)
