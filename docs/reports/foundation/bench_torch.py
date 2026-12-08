"""Embedding latency of the official implementation (PyTorch), for the same
model, windows and hardware as `bench.py --latency`:

    pip install chronos-forecasting
    python docs/reports/foundation/bench_torch.py [threads]
"""
import json
import sys
import time

import numpy as np
import torch
from chronos import ChronosPipeline

sys.path.insert(0, __import__("os").path.dirname(__file__))
N, WIDTH = 300, 64


def windows():
    # Same generator and seed as bench.make_stream("abrupt", 1), without importing fugaxml.
    rng = np.random.default_rng(1)
    t = np.arange(WIDTH)
    X = np.empty((N, WIDTH))
    for i in range(N):
        kind = int(rng.integers(3))
        level, period, phase = rng.uniform(5, 50), rng.uniform(8, 20), rng.uniform()
        u = (t / period + phase) % 1.0
        wave = [np.sin(2 * np.pi * u), 2 * u - 1, np.where(u < 0.5, 1.0, -1.0)][kind]
        X[i] = level * (1 + rng.uniform(0.2, 0.5) * wave) + rng.normal(0, 0.02 * level, WIDTH)
    return X


if len(sys.argv) > 1:
    torch.set_num_threads(int(sys.argv[1]))
start = time.perf_counter()
pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-tiny", revision="29d808298f1a62493e7b9a5e08529d0d930fa189")
load = time.perf_counter() - start
times = []
for row in windows():
    series = torch.tensor(row, dtype=torch.float32)
    start = time.perf_counter()
    pipe.embed(series)
    times.append(time.perf_counter() - start)
print(json.dumps({"threads": torch.get_num_threads(), "load_seconds": load,
                  "median_ms": 1e3 * float(np.median(times)), "p95_ms": 1e3 * float(np.percentile(times, 95))}))
