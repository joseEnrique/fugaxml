"""Online transfer learning benchmark (docs/reports/2026-12-08-foundation.md).

    python docs/reports/foundation/bench.py            # accuracy, writes results.json
    python docs/reports/foundation/bench.py --latency  # embedding latency only

Each instance is a window of 64 values whose class is its waveform (sine,
sawtooth or square) with random level, amplitude, period and phase. The four
streams differ in how the concept drifts. Every model is evaluated
test-then-train on the same windows; the encoder is frozen and embeds each
window on its own, so embedding the stream first cannot leak anything.
"""
import json
import os
import resource
import sys
import time

import numpy as np

from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree, NaiveBayes
from fugaxml.core import Instance
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import FoundationModel
from fugaxml.stream import NumpyStream

HERE = os.path.dirname(os.path.abspath(__file__))
N, WIDTH, RECOVERY, WARMUP = 3000, 64, 300, 500


def shape(kind, t, period, phase):
    u = (t / period + phase) % 1.0
    return [np.sin(2 * np.pi * u), 2 * u - 1, np.where(u < 0.5, 1.0, -1.0)][kind]


def make_stream(drift, seed):
    """Returns windows, labels and the positions where the concept changes."""
    rng = np.random.default_rng(seed)
    t = np.arange(WIDTH)
    X, y = np.empty((N, WIDTH)), np.empty(N, dtype=np.int64)
    swap = np.array([1, 2, 0])  # the second concept renames the classes
    for i in range(N):
        kind = int(rng.integers(3))
        level, period, phase = rng.uniform(5, 50), rng.uniform(8, 20), rng.uniform()
        wave = shape(kind, t, period, phase)
        label = kind
        if drift == "abrupt":
            label = swap[kind] if i >= N // 2 else kind
        elif drift == "gradual":  # the new concept takes over between 1350 and 1650
            label = swap[kind] if rng.uniform() < np.clip((i - 1350) / 300, 0, 1) else kind
        elif drift == "recurring":
            label = swap[kind] if N // 3 <= i < 2 * N // 3 else kind
        elif drift == "incremental":  # each class slowly turns into the next waveform
            alpha = np.clip((i - N // 3) / (N // 3), 0, 1)
            wave = (1 - alpha) * wave + alpha * shape(swap[kind], t, period, phase)
        X[i] = level * (1 + rng.uniform(0.2, 0.5) * wave) + rng.normal(0, 0.02 * level, WIDTH)
        y[i] = label
    changes = {"abrupt": [N // 2], "gradual": [1650], "recurring": [N // 3, 2 * N // 3], "incremental": [2 * N // 3]}[drift]
    return X, y, changes


def online(A, y, learner_class, **params):
    stream = NumpyStream(A, y)
    start = time.perf_counter()
    result = prequential_evaluation(stream, learner_class(stream.get_schema(), **params), store_predictions=True)
    return np.asarray(result.predictions()), (time.perf_counter() - start) / len(y)


def static_head(E, y):
    """Naive Bayes trained on the first WARMUP embeddings, then never updated."""
    stream = NumpyStream(E, y)
    schema = stream.get_schema()
    head = NaiveBayes(schema)
    predictions = np.empty(len(y), dtype=np.int64)
    start = time.perf_counter()
    for i, instance in enumerate(stream):
        p = head.predict(instance)
        predictions[i] = 0 if p is None else p
        if i < WARMUP:
            head.train(instance)
    return predictions, (time.perf_counter() - start) / len(y)


def score(predictions, y, changes):
    hit = predictions == y
    after = np.mean([hit[c:c + RECOVERY].mean() for c in changes])
    return {"accuracy": 100 * hit.mean(), "after_drift": 100 * after, "last_500": 100 * hit[-500:].mean()}


def latency(encoder, X, n=300):
    times = []
    for row in X[:n]:
        start = time.perf_counter()
        encoder.embed(row)
        times.append(time.perf_counter() - start)
    return {"median_ms": 1e3 * float(np.median(times)), "p95_ms": 1e3 * float(np.percentile(times, 95))}


def main():
    start = time.perf_counter()
    encoder = FoundationModel.from_pretrained("amazon/chronos-t5-tiny")
    load_seconds = time.perf_counter() - start
    if "--latency" in sys.argv:
        print(json.dumps({"load_seconds": load_seconds, **latency(encoder, make_stream("abrupt", 1)[0])}))
        return
    out = {"model": encoder.info, "load_seconds_cached": load_seconds, "streams": {}}
    for drift in ["abrupt", "gradual", "recurring", "incremental"]:
        X, y, changes = make_stream(drift, seed=1)
        start = time.perf_counter()
        E = encoder.embed(X)
        embed = (time.perf_counter() - start) / N
        rows = {}
        for name, learner, params in [
            ("NaiveBayes", NaiveBayes, {}),
            ("HoeffdingTree", HoeffdingTree, {}),
            ("AdaptiveRandomForest", AdaptiveRandomForestClassifier, {"ensemble_size": 10}),
        ]:
            p, seconds = online(X, y, learner, **params)
            rows[f"raw windows + online {name}"] = {**score(p, y, changes), "ms_per_instance": 1e3 * seconds}
            p, seconds = online(E, y, learner, **params)
            rows[f"frozen encoder + online {name}"] = {**score(p, y, changes), "ms_per_instance": 1e3 * (seconds + embed)}
        p, seconds = static_head(E, y)
        rows["frozen encoder + static NaiveBayes"] = {**score(p, y, changes), "ms_per_instance": 1e3 * (seconds + embed)}
        out["streams"][drift] = {"changes": changes, "embed_ms": 1e3 * embed, "results": rows}
        print(f"\n{drift} (concept changes at {changes}; embedding {1e3 * embed:.2f} ms per window)")
        for name, r in sorted(rows.items()):
            print(f"  {name:44s} acc {r['accuracy']:5.1f}  after drift {r['after_drift']:5.1f}  last 500 {r['last_500']:5.1f}  {r['ms_per_instance']:6.2f} ms")
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print(f"\npeak memory {out['peak_rss_mb']:.0f} MB, model load (cached) {load_seconds:.2f} s")


if __name__ == "__main__":
    main()
