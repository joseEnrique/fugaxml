"""Timestral as an encoder on the two UEA datasets of bench_variates.py
(docs/reports/2026-12-21-foundation-timestral.md):

    python docs/reports/foundation/bench_timestral.py DEVICE PTBXL_CACHE OUT.json [model ...]

LSST and WalkingSittingStanding, every variable whole and each on its own,
LoRA rank 8, seeds 1 and 2, the first 5,000 shuffled series, test-then-train:
the cell "lengths | ... | every variable whole | ... | each on its own" of
bench_variates_more.py, where the Chronos models were measured. The second
argument is not used (it is there for the arguments of bench_variates.py).
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_variates_more as more  # noqa: E402

from fugaxml.foundation import LoRA, OnlineAdapterLearner, load_timestral  # noqa: E402

base = more.base

if __name__ == "__main__":
    results = json.load(open(base.OUT)) if os.path.exists(base.OUT) else {"device": base.DEVICE, "torch": torch.__version__}
    for name in base.UEA:
        X3, y_all = base.uea(name)
        for seed in (1, 2):
            order = np.random.default_rng(seed).permutation(len(y_all))[:base.N]
            X, y = np.ascontiguousarray(X3[order].reshape(len(order), -1)), y_all[order].astype(np.int64)
            for model_id in base.MODELS:
                key = f"lengths | {name} | every variable whole | {model_id} | each on its own | {seed}"
                if key not in results:
                    build = lambda schema: OnlineAdapterLearner(schema, load_timestral(model_id, device=base.DEVICE), seed=seed, variates=X3.shape[1],  # noqa: E731
                                                                adapter=LoRA(rank=8, alpha=16, target_modules=("wQKV", "wO")))
                    results[key] = more.score(X, y, False, build)
                    print(key, {k: round(v, 1) for k, v in results[key].items()}, flush=True)
                    json.dump(results, open(base.OUT, "w"), indent=1)
