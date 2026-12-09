"""Forgetting mitigation and drift actions (docs/reports/2026-12-09-foundation-forgetting.md):

    DEVICE=cuda python docs/reports/foundation/bench_forgetting.py   # writes results_forgetting.json

Model amazon/chronos-t5-tiny, LoRA rank 8 at 1e-3 (the settings of the
adaptation report), seeds 1 to 3. Three experiments:

- forgetting: task A (sine against sawtooth), then task B (square against
  triangle) with no A instance; accuracy on held-out A after B.
- recurring: the stream of bench.py whose first concept returns.
- signal: 1,500 windows of sine and sawtooth, then 1,500 of square and
  triangle (the inputs change at 1,500), with each drift signal on a
  head-only learner. Run twice: with the true classes, and with labels
  drawn at random, where only a signal that looks at the inputs can react.

Experiments can be named on the command line; results are merged into the file.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_adapt  # noqa: E402
from bench import make_stream  # noqa: E402

from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402
from fugaxml.foundation.replay import PrioritizedReplay  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

DEVICE, SEEDS = os.environ.get("DEVICE", "cpu"), (1, 2, 3)


def model():
    return FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch", device=DEVICE)


def lora(**kwargs):
    return dict(adapter=LoRA(rank=8, alpha=16), learning_rate=1e-3, **kwargs)


def instances(X, y):
    for x, label in zip(X, y):
        yield type("I", (), {"x": x, "y_index": int(label)})


def forgetting(seed):
    schema = NumpyStream(*bench_adapt.task([0, 1, 2, 3], 40, 0)).get_schema()
    A, B = bench_adapt.task([0, 1], 1000, 10 * seed + 1), bench_adapt.task([2, 3], 1000, 10 * seed + 2)
    hold_a, hold_b = bench_adapt.task([0, 1], 300, 10 * seed + 3), bench_adapt.task([2, 3], 300, 10 * seed + 4)
    learners = {
        "no replay": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=0, **lora(seed=seed)),
        "EWC 100, no replay in training": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=128, replay_ratio=0, ewc=100.0, **lora(seed=seed)),
        "EWC 10000, no replay in training": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=128, replay_ratio=0, ewc=1e4, **lora(seed=seed)),
        "reservoir 32": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=32, **lora(seed=seed)),
        "prioritised 32": lambda: OnlineAdapterLearner(schema, model(), replay=PrioritizedReplay(32, seed), **lora(seed=seed)),
        "reservoir 32 + distillation 1": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=32, distill=1.0, **lora(seed=seed)),
        "reservoir 32 + EWC 100": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=32, ewc=100.0, **lora(seed=seed)),
        "reservoir 128": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=128, **lora(seed=seed)),
        "prioritised 128": lambda: OnlineAdapterLearner(schema, model(), replay=PrioritizedReplay(128, seed), **lora(seed=seed)),
        "reservoir 128 + distillation 1": lambda: OnlineAdapterLearner(schema, model(), replay_buffer_size=128, distill=1.0, **lora(seed=seed)),
    }
    held = lambda learner, data: 100 * float(np.mean([learner.predict(i) == i.y_index for i in instances(*data)]))
    out = {}
    for name, build in learners.items():
        learner = build()
        for i in instances(*A):
            learner.train(i)
        learner.flush()
        learner.consolidate()  # the end of task A; only matters with ewc
        a_before = held(learner, hold_a)
        for i in instances(*B):
            learner.train(i)
        learner.flush()
        out[name] = {"A_after_A": a_before, "A_after_B": held(learner, hold_a), "B_after_B": held(learner, hold_b)}
    return out


def recurring(seed):
    X, y, changes = make_stream("recurring", seed=seed)
    schema = NumpyStream(X, y).get_schema()
    out = {}
    for name, actions in [("clear replay + boost (default)", ("clear_replay", "boost_learning_rate")),
                          ("switch adapter + clear replay + boost", ("switch_adapter", "clear_replay", "boost_learning_rate"))]:
        learner = DriftAwareFoundationLearner(schema, model(), ADWIN(), "continuous", on_drift=actions, **lora(seed=seed))
        hits, _ = bench_adapt.prequential(learner, X, y)
        back = changes[1]  # the first concept returns here
        out[name] = {"accuracy": 100 * hits.mean(), "after_return_300": 100 * hits[back:back + 300].mean(),
                     "after_first_change_300": 100 * hits[changes[0]:changes[0] + 300].mean(),
                     "drifts": learner.telemetry["drifts"], "switches": learner.telemetry["switches"],
                     "events": [(e["instance"], e["switched"]) for e in learner.events]}
    return out


def signal(seed):
    XA, yA = bench_adapt.task([0, 1], 1500, 10 * seed + 5)
    XB, yB = bench_adapt.task([2, 3], 1500, 10 * seed + 6)
    X, y = np.concatenate([XA, XB]), np.concatenate([yA, yB])
    schema = NumpyStream(*bench_adapt.task([0, 1, 2, 3], 40, 0)).get_schema()
    out = {}
    for labels, target in (("true classes", y), ("random labels", np.random.default_rng(seed).integers(0, 4, len(y)))):
        for name in ("error", "confidence", "embedding"):
            learner = DriftAwareFoundationLearner(schema, model(), ADWIN(), "continuous", signal=name, seed=seed)
            hits = []
            for i in instances(X, target):
                hits.append(learner.predict(i) == i.y_index)
                learner.train(i)
            out[f"{labels}, {name}"] = {"accuracy": 100 * float(np.mean(hits)), "drifts": learner.telemetry["drifts"],
                                        "detections_at": [e["instance"] for e in learner.events]}
    return out


if __name__ == "__main__":
    path = os.path.join(HERE, "results_forgetting.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    results.update(device=DEVICE, seeds=SEEDS)
    for name, experiment in (("forgetting", forgetting), ("recurring", recurring), ("signal", signal)):
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        results[name] = {}
        for seed in SEEDS:
            results[name][seed] = experiment(seed)
            print(name, seed, json.dumps(results[name][seed], default=float), flush=True)
            json.dump(results, open(path, "w"), indent=1, default=float)
