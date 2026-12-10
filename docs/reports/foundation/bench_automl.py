"""FoundationAutoML against each of its candidates run alone
(docs/reports/2026-12-10-foundation-automl.md):

    python docs/reports/foundation/bench_automl.py DEVICE OUT.json

Streams: the abrupt and the recurring stream of bench.py (3,000 windows,
three seeds) and two UCR datasets (ECG5000 and ElectricDevices, as in
bench_real.py). Each candidate is run alone, test-then-train, and then the
selector over all of them, with and without budgets, going through
the candidates once or again and again (`cycles=None`).
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench import make_stream  # noqa: E402

from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree  # noqa: E402
from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.evaluation import prequential_evaluation  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationAutoML, FoundationModel, LoRA, OnlineAdapterLearner, OnlineTransferLearner  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

DEVICE, OUT = sys.argv[1], sys.argv[2]
torch.set_num_threads(4)


def load(model_id):
    return FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE)


def candidates(schema, seed):
    """Encoder, head, adapter, replay and drift policy vary; order: cheapest first."""
    return {
        "bolt-tiny + Hoeffding tree": lambda: OnlineTransferLearner(schema, load("amazon/chronos-bolt-tiny"), HoeffdingTree),
        "t5-tiny + random forest": lambda: OnlineTransferLearner(schema, load("amazon/chronos-t5-tiny"), lambda s: AdaptiveRandomForestClassifier(s, ensemble_size=10)),
        "t5-tiny, linear head": lambda: OnlineAdapterLearner(schema, load("amazon/chronos-t5-tiny"), seed=seed),
        "t5-tiny, LoRA 8, drift-aware": lambda: DriftAwareFoundationLearner(
            schema, load("amazon/chronos-t5-tiny"), ADWIN(), "continuous", adapter=LoRA(rank=8, alpha=16), seed=seed),
        "bolt-tiny, LoRA 4, no replay": lambda: OnlineAdapterLearner(
            schema, load("amazon/chronos-bolt-tiny"), adapter=LoRA(rank=4, alpha=8), replay_buffer_size=0, seed=seed),
        "chronos-3-tiny, LoRA 8, drift-aware, reset head": lambda: DriftAwareFoundationLearner(
            schema, load("amazon/chronos-3-tiny"), ADWIN(), "continuous", on_drift=("clear_replay", "reset_head", "boost_learning_rate"),
            adapter=LoRA(rank=8, alpha=16), seed=seed),
    }


def run(X, y, learner):
    stream = NumpyStream(X, y)
    start = time.perf_counter()
    r = prequential_evaluation(stream, learner, optimise=False, store_predictions=True, store_y=True)
    hits = r.predictions() == r.ground_truth_y()
    return {"accuracy": 100 * float(hits.mean()), "last_third": 100 * float(hits[-len(hits) // 3:].mean()), "seconds": time.perf_counter() - start}


def ucr(name):
    from bench_real import load as load_ucr

    X, y = load_ucr(name)
    order = np.random.default_rng(0).permutation(len(y))[:3000]
    return X[order], y[order]


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__}
    streams = {f"{kind} {seed}": (lambda kind=kind, seed=seed: make_stream(kind, seed=seed)[:2]) for kind in ("abrupt", "recurring") for seed in (1, 2, 3)}
    streams.update({name: (lambda name=name: ucr(name)) for name in ("ECG5000", "ElectricDevices")})
    for stream_name, make in streams.items():
        X, y = make()
        schema, seed = NumpyStream(X, y).get_schema(), int(stream_name[-1]) if stream_name[-1].isdigit() else 1
        runs = {name: build for name, build in candidates(schema, seed).items()}
        selectors = {
            "AutoML, no budget": dict(grace_period=256),
            "AutoML, 3 candidates": dict(grace_period=256, max_candidates=3),
            "AutoML, 20 s for challengers": dict(grace_period=256, time_budget=20),
            "AutoML, 40 MB of weights": dict(grace_period=256, memory_budget=40e6),
            "AutoML, cycling, no budget": dict(grace_period=256, cycles=None),
            "AutoML, cycling, 60 s for challengers": dict(grace_period=256, cycles=None, time_budget=60),
        }
        for name, build in list(runs.items()) + [(n, None) for n in selectors]:
            key = f"{stream_name} | {name}"
            if key in results:
                continue
            if build is not None:
                results[key] = run(X, y, build())
            else:
                automl = FoundationAutoML(schema, candidates(schema, seed), **selectors[name])
                results[key] = {**run(X, y, automl), "chosen": automl.incumbent, "telemetry": automl.telemetry, "history": automl.history}
            print(key, {k: v for k, v in results[key].items() if k != "history"}, flush=True)
            json.dump(results, open(OUT, "w"), indent=1)
