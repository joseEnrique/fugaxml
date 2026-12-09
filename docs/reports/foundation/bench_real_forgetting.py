"""Distillation, adapter switching and the embedding drift signal on real
series (docs/reports/2026-12-09-foundation-forgetting.md, section "Real data"):

    python docs/reports/foundation/bench_real_forgetting.py [device] [dataset ...]

UCR datasets as in bench_real.py, amazon/chronos-t5-tiny, LoRA rank 8 at
1e-3, seeds 1 to 3. Writes results_real_forgetting.json.

- forgetting and signal (datasets with four classes or more): the classes are
  dealt into two groups, by frequency; task A is up to 1,500 series of the
  first group, task B of the second, 300 more of each held out.
- recurring (every dataset): 3,000 shuffled series; class k is labelled k + 1
  from 1,000 to 2,000 and the original labels return after that.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_adapt  # noqa: E402
from bench_real import DATASETS, DEVICE, SEEDS, load  # noqa: E402

from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

HOLD, TASK, N = 300, 1500, 3000


def model():
    return FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch", device=DEVICE)


def lora(seed):
    return dict(adapter=LoRA(rank=8, alpha=16), learning_rate=1e-3, seed=seed)


def instances(X, y):
    for x, label in zip(X, y):
        yield type("I", (), {"x": x, "y_index": int(label)})


def tasks(X, y, seed):
    """(task A, held-out A, task B, held-out B), each (X, y), of equal task sizes."""
    by_count = np.argsort(-np.bincount(y), kind="stable")
    order = np.random.default_rng(seed).permutation(len(y))
    parts = [order[np.isin(y[order], by_count[g::2])] for g in (0, 1)]
    size = min(TASK, min(len(p) for p in parts) - HOLD)
    out = []
    for p in parts:
        out += [(np.ascontiguousarray(X[p[HOLD:HOLD + size]]), y[p[HOLD:HOLD + size]]), (np.ascontiguousarray(X[p[:HOLD]]), y[p[:HOLD]])]
    return out


def forgetting(X, y, seed, schema):
    A, hold_a, B, hold_b = tasks(X, y, seed)
    held = lambda learner, data: 100 * float(np.mean([learner.predict(i) == i.y_index for i in instances(*data)]))
    out = {"task_size": len(A[1])}
    for name, options in [("no replay", dict(replay_buffer_size=0)),
                          ("reservoir 32", dict(replay_buffer_size=32)),
                          ("reservoir 32 + distillation", dict(replay_buffer_size=32, distill=1.0)),
                          ("reservoir 128", dict(replay_buffer_size=128)),
                          ("reservoir 128 + distillation", dict(replay_buffer_size=128, distill=1.0))]:
        learner = OnlineAdapterLearner(schema, model(), **options, **lora(seed))
        for i in instances(*A):
            learner.train(i)
        learner.flush()
        a_before = held(learner, hold_a)
        for i in instances(*B):
            learner.train(i)
        learner.flush()
        out[name] = {"A_after_A": a_before, "A_after_B": held(learner, hold_a), "B_after_B": held(learner, hold_b)}
    return out


def signal(X, y, seed, schema):
    A, _, B, _ = tasks(X, y, seed)
    Xs, ys = np.concatenate([A[0], B[0]]), np.concatenate([A[1], B[1]])
    out = {"change_at": len(A[1])}
    for labels, target in (("true classes", ys), ("random labels", np.random.default_rng(seed).integers(0, y.max() + 1, len(ys)))):
        for name in ("error", "confidence", "embedding"):
            learner = DriftAwareFoundationLearner(schema, model(), ADWIN(), "continuous", signal=name, seed=seed)
            bench_adapt.prequential(learner, Xs, target)
            out[f"{labels}, {name}"] = [e["instance"] for e in learner.events]
    return out


def recurring(X, y, seed, schema):
    order = np.random.default_rng(seed).permutation(len(y))[:N]
    Xs, ys = np.ascontiguousarray(X[order]), y[order].copy()
    ys[N // 3:2 * N // 3] = (ys[N // 3:2 * N // 3] + 1) % (y.max() + 1)
    out = {}
    for name, actions in [("default", ("clear_replay", "boost_learning_rate")),
                          ("switch_adapter", ("switch_adapter", "clear_replay", "boost_learning_rate"))]:
        learner = DriftAwareFoundationLearner(schema, model(), ADWIN(), "continuous", on_drift=actions, **lora(seed))
        hits, _ = bench_adapt.prequential(learner, Xs, ys)
        back = 2 * N // 3
        out[name] = {"accuracy": 100 * float(hits.mean()), "before_first_change_300": 100 * float(hits[N // 3 - 300:N // 3].mean()),
                     "after_return_300": 100 * float(hits[back:back + 300].mean()),
                     "events": [(e["instance"], e["switched"]) for e in learner.events]}
    return out


if __name__ == "__main__":
    path = os.path.join(HERE, "results_real_forgetting.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    for name in sys.argv[2:] or DATASETS:
        X, y = load(name)
        schema = NumpyStream(np.ascontiguousarray(X[:len(np.unique(y)) * 4]), np.arange(len(np.unique(y)) * 4) % len(np.unique(y))).get_schema()
        experiments = [recurring] + ([forgetting, signal] if y.max() >= 3 else [])
        results[name] = {"classes": int(y.max() + 1)}
        for experiment in experiments:
            results[name][experiment.__name__] = {}
            for seed in SEEDS:
                results[name][experiment.__name__][seed] = r = experiment(X, y, seed, schema)
                print(name, experiment.__name__, seed, json.dumps(r, default=float), flush=True)
                json.dump(results, open(path, "w"), indent=1, default=float)
