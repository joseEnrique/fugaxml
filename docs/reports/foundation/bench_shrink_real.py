"""What to do with the head at a drift, on real series and four model
families (docs/reports/2026-12-11-foundation-shrink-head.md):

    python docs/reports/foundation/bench_shrink_real.py DEVICE OUT.json [model ...]

The streams of bench_real.py: 5,000 shuffled series of three UCR datasets
(ECG5000, ElectricDevices, FordA),
"stationary" (every detection is a false alarm, as far as the labels go) and
"label_swap" (class k is labelled k + 1 from the middle on). Drift-aware
learner with ADWIN, LoRA rank 8, default rates; the head is kept, reset or
shrunk at each detection. Seeds 1 and 2. When the default run has no
detection the other variants are the same run and are not repeated.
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
from bench_real import N, RECOVERY, load, stream  # noqa: E402

from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

DEVICE, OUT = sys.argv[1], sys.argv[2]
MODELS = sys.argv[3:] or ["amazon/chronos-t5-tiny", "amazon/chronos-bolt-tiny", "autogluon/chronos-2-small", "amazon/chronos-3-tiny"]
DATASETS = ["ECG5000", "ElectricDevices", "FordA"]
VARIANTS = {
    "keep the head (default)": dict(on_drift=("clear_replay", "boost_learning_rate")),
    "reset the head": dict(on_drift=("clear_replay", "reset_head", "boost_learning_rate")),
    "shrink to a tenth": dict(on_drift=("clear_replay", "shrink_head", "boost_learning_rate"), head_shrink=0.1),
    "shrink to a half": dict(on_drift=("clear_replay", "shrink_head", "boost_learning_rate"), head_shrink=0.5),
}

if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__, "n": N}
    for dataset in DATASETS:
        X_all, y_all = load(dataset)
        for scenario in ("stationary", "label_swap"):
            for seed in (1, 2):
                X, y = stream(X_all, y_all, seed, scenario)
                schema = NumpyStream(X, y).get_schema()
                for model_id in MODELS:
                    for name, options in VARIANTS.items():
                        key = f"{dataset} | {scenario} | {model_id} | {name} | {seed}"
                        if key in results:
                            continue
                        default = results.get(f"{dataset} | {scenario} | {model_id} | {next(iter(VARIANTS))} | {seed}")
                        if default is not None and default["drifts"] == 0:  # no detection: the variants never act, the run is the same
                            results[key] = {**default, "same_run_as_default": True}
                            continue
                        model = FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE)
                        learner = DriftAwareFoundationLearner(schema, model, ADWIN(), "continuous", adapter=LoRA(rank=8, alpha=16), seed=seed, **options)
                        start = time.perf_counter()
                        hits = bench_adapt.prequential(learner, X, y)[0]
                        results[key] = {"accuracy": 100 * float(np.mean(hits)), "drifts": learner.telemetry["drifts"], "seconds": time.perf_counter() - start}
                        if scenario == "label_swap":
                            results[key]["after_drift"] = 100 * float(np.mean(hits[N // 2:N // 2 + RECOVERY]))
                        print(key, {k: round(v, 1) for k, v in results[key].items()}, flush=True)
                        json.dump(results, open(OUT, "w"), indent=1)
