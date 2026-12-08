"""Continual adaptation benchmark (docs/reports/2026-12-09-foundation-adaptation.md).

    python docs/reports/foundation/bench_adapt.py            # writes results_adapt.json
    python docs/reports/foundation/bench_adapt.py --tune     # learning-rate search on another seed

Needs the PyTorch backend (pip install "fugaxml[foundation]"). Streams are
those of bench.py. Every learner starts from a freshly loaded model.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import N, RECOVERY, WIDTH, make_stream, shape  # noqa: E402

from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402
from fugaxml.foundation.replay import ClassBalancedReplay  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(4)


def model():
    return FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch")


def prequential(learner, X, y):
    hits, predict_seconds = np.empty(len(y), dtype=bool), 0.0
    for i, instance in enumerate(NumpyStream(X, y)):
        start = time.perf_counter()
        hits[i] = learner.predict(instance) == instance.y_index
        predict_seconds += time.perf_counter() - start
        learner.train(instance)
    learner.flush()
    return hits, predict_seconds


def row(learner, hits, predict_seconds, changes):
    t = learner.telemetry
    return {
        "accuracy": 100 * hits.mean(),
        "after_drift": 100 * float(np.mean([hits[c:c + RECOVERY].mean() for c in changes])),
        "last_500": 100 * hits[-500:].mean(),
        "updates": t["updates"],
        "drifts": t.get("drifts"),
        "predict_ms": 1e3 * predict_seconds / len(hits),
        "update_ms_per_instance": 1e3 * t["update_seconds"] / len(hits),
        "trainable_parameters": t["trainable_parameters"],
    }


def strategies(schema):
    lora, lr = LoRA(rank=8, alpha=16), 1e-3
    aware = dict(adapter=lora, learning_rate=lr)
    return {
        "3. frozen encoder + online linear head": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=0),
        "4. online LoRA": lambda: OnlineAdapterLearner(schema, model(), adapter=lora, learning_rate=lr, replay_buffer_size=0),
        "5. online LoRA + reservoir replay": lambda: OnlineAdapterLearner(schema, model(), adapter=lora, learning_rate=lr),
        "6a. drift-aware LoRA, continuous": lambda: DriftAwareFoundationLearner(schema, model(), ADWIN(), "continuous", **aware),
        "6b. drift-aware LoRA, drift-triggered": lambda: DriftAwareFoundationLearner(schema, model(), ADWIN(), "drift_triggered", **aware),
        "6c. drift-aware LoRA, hybrid": lambda: DriftAwareFoundationLearner(schema, model(), ADWIN(), "hybrid", **aware),
    }


def drift_benchmark():
    out = {}
    for drift in ["abrupt", "gradual", "recurring", "incremental"]:
        X, y, changes = make_stream(drift, seed=1)
        schema = NumpyStream(X, y).get_schema()
        out[drift] = {}
        print(f"\n{drift} (concept changes at {changes})", flush=True)
        for name, build in strategies(schema).items():
            learner = build()
            hits, seconds = prequential(learner, X, y)
            r = out[drift][name] = row(learner, hits, seconds, changes)
            print(f"  {name:40s} acc {r['accuracy']:5.1f}  after drift {r['after_drift']:5.1f}  last 500 {r['last_500']:5.1f}"
                  f"  updates {r['updates']:3d}  drifts {r['drifts']}  predict {r['predict_ms']:.1f} ms  update {r['update_ms_per_instance']:.2f} ms/inst", flush=True)
    return out


def task(classes, n, seed):
    """Windows of the given waveform classes (0 sine, 1 sawtooth, 2 square, 3 triangle)."""
    rng = np.random.default_rng(seed)
    t = np.arange(WIDTH)
    X, y = np.empty((n, WIDTH)), rng.choice(classes, n)
    for i in range(n):
        level, period, phase = rng.uniform(5, 50), rng.uniform(8, 20), rng.uniform()
        u = (t / period + phase) % 1.0
        wave = shape(y[i], t, period, phase) if y[i] < 3 else 4 * np.abs(u - 0.5) - 1
        X[i] = level * (1 + rng.uniform(0.2, 0.5) * wave) + rng.normal(0, 0.02 * level, WIDTH)
    return X, y


def forgetting_benchmark():
    """Task A (sine against sawtooth) and then task B (square against
    triangle), with no A instance during B. Accuracy on held-out A windows
    is measured after A and again after B; the drop is the forgetting."""
    schema = NumpyStream(*task([0, 1, 2, 3], 40, 0)).get_schema()  # a schema with the four classes
    XA, yA = task([0, 1], 1000, 1)
    XB, yB = task([2, 3], 1000, 2)
    holdA, holdB = task([0, 1], 300, 3), task([2, 3], 300, 4)
    lora = dict(adapter=LoRA(rank=8, alpha=16), learning_rate=1e-3)
    learners = {
        "linear head, no replay": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=0),
        "linear head + reservoir replay (1024)": lambda: OnlineAdapterLearner(schema, model()),
        "LoRA, no replay": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=0, **lora),
        "LoRA + reservoir replay (1024)": lambda: OnlineAdapterLearner(schema, model(), **lora),
        "LoRA + class-balanced replay (1024)": lambda: OnlineAdapterLearner(schema, model(), replay=ClassBalancedReplay(1024), **lora),
        "LoRA + reservoir replay (128)": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=128, **lora),
    }

    def stream(X, y):
        for x, label in zip(X, y):
            yield type("I", (), {"x": x, "y_index": int(label)})

    def held_accuracy(learner, held):
        return 100 * float(np.mean([learner.predict(i) == i.y_index for i in stream(*held)]))

    out = {}
    print("\nforgetting (task A then task B)", flush=True)
    for name, build in learners.items():
        learner = build()
        for instance in stream(XA, yA):
            learner.train(instance)
        learner.flush()
        a_after_a = held_accuracy(learner, holdA)
        for instance in stream(XB, yB):
            learner.train(instance)
        learner.flush()
        a_after_b, b_after_b = held_accuracy(learner, holdA), held_accuracy(learner, holdB)
        out[name] = {"A_after_A": a_after_a, "A_after_B": a_after_b, "forgetting": a_after_a - a_after_b, "B_after_B": b_after_b}
        print(f"  {name:38s} A after A {a_after_a:5.1f}  A after B {a_after_b:5.1f}  forgetting {a_after_a - a_after_b:5.1f}  B after B {b_after_b:5.1f}", flush=True)
    return out


def tune():
    X, y, changes = make_stream("abrupt", seed=7)
    X, y, changes = X[750:2250], y[750:2250], [750]
    schema = NumpyStream(X, y).get_schema()
    for head_lr in (1e-2, 5e-2, 2e-1):
        for lora_lr in (None, 1e-4, 1e-3):
            adapter = None if lora_lr is None else LoRA(rank=8, alpha=16)
            learner = OnlineAdapterLearner(schema, model(), adapter=adapter, head_learning_rate=head_lr, learning_rate=lora_lr or 0.0)
            hits, _ = prequential(learner, X, y)
            print(f"head lr {head_lr:<5} lora lr {lora_lr}: before drift {100 * hits[:750].mean():.1f}, after {100 * hits[750:].mean():.1f}", flush=True)


if __name__ == "__main__":
    if "--tune" in sys.argv:
        tune()
    else:
        results = {"drift": drift_benchmark(), "forgetting": forgetting_benchmark(), "threads": torch.get_num_threads()}
        json.dump(results, open(os.path.join(HERE, "results_adapt.json"), "w"), indent=1)
