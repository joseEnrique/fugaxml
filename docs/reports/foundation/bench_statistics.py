"""`statistics=k` in the learners: the absolute statistics that scaling each
series removes, next to the embedding of a frozen model and into the head of
an adapted one (docs/reports/2026-12-21-foundation-statistics.md):

    python docs/reports/foundation/bench_statistics.py DEVICE PAMAP2_DIR OUT.json [model ...]

Data, windows and order as in bench_source_rates.py (PAMAP2, 5,000 shuffled
windows, seeds 1 and 2, test-then-train). "Frozen": `OnlineTransferLearner`
with an adaptive random forest of 10 trees. "LoRA": `OnlineAdapterLearner`
with rank 8, as in bench_source_rates.py, where `statistics=0` was measured.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_source_rates as source  # noqa: E402  (DEVICE, OUT and MODELS from the same arguments)

from fugaxml.classifier import AdaptiveRandomForestClassifier  # noqa: E402
from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner, OnlineTransferLearner, load_timestral  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

base = source.base

if __name__ == "__main__":
    results = json.load(open(base.OUT)) if os.path.exists(base.OUT) else {"device": base.DEVICE, "torch": torch.__version__}
    motion, beats, held, y_all = source.pamap2(sys.argv[2])
    flat = motion.reshape(len(motion), -1)
    data = {"motion": (flat, 6, (0, 1, 8)), "motion and heart rate": (np.hstack([flat, beats]), [source.WINDOW] * 6 + [source.BEATS], (8,))}
    for seed in (1, 2):
        order = np.random.default_rng(seed).permutation(len(y_all))[:source.N]
        for model_id in base.MODELS:
            for name, (X_all, variates, ks) in data.items():
                X, y = np.ascontiguousarray(X_all[order]), y_all[order]
                for kind in ("frozen", "LoRA"):
                    for k in ks:
                        key = f"{kind} | {name} | statistics={k} | {model_id} | {seed}"
                        if key in results or (kind == "LoRA" and k == 0 and "Timestral" not in model_id):  # Chronos without statistics is in bench_source_rates
                            continue
                        timestral = "Timestral" in model_id
                        model = load_timestral(model_id, device=base.DEVICE) if timestral else FoundationModel.from_pretrained(model_id, backend="torch", device=base.DEVICE)
                        schema = NumpyStream(X, y).get_schema()
                        if kind == "frozen":
                            learner = OnlineTransferLearner(schema, model, lambda s: AdaptiveRandomForestClassifier(s, ensemble_size=10, random_seed=seed),
                                                            variates=variates, statistics=k)
                        else:
                            learner = OnlineAdapterLearner(schema, model, adapter=LoRA(rank=8, alpha=16, **({"target_modules": ("wQKV", "wO")} if timestral else {})),
                                                           seed=seed, variates=variates, statistics=k)
                        start, hits = time.perf_counter(), 0
                        for instance in NumpyStream(X, y):
                            hits += learner.predict(instance) == instance.y_index
                            learner.train(instance)
                        results[key] = {"accuracy": 100 * hits / len(y), "seconds": time.perf_counter() - start}
                        print(key, {a: round(b, 1) for a, b in results[key].items()}, flush=True)
                        json.dump(results, open(base.OUT, "w"), indent=1)
