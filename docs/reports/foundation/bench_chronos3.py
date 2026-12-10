"""Why online LoRA adaptation of Chronos-3 is unstable after a drift
(docs/reports/2026-12-10-foundation-chronos3.md).

    python docs/reports/foundation/bench_chronos3.py DEVICE OUT.json [model ...]

The abrupt stream of bench.py (3,000 windows, the labels are renamed at
1,500), DriftAwareFoundationLearner with the "continuous" policy and
LoRA(rank 8), seeds 1 to 3, one variant of the learner at a time. Besides
accuracy it records, at every optimisation step, the loss, the gradient
norm, the learning rates and the size of the pooled embeddings, so that a
divergence can be seen where it starts.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench import make_stream  # noqa: E402

from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

DEVICE, OUT = sys.argv[1], sys.argv[2]
MODELS = sys.argv[3:] or ["amazon/chronos-3-tiny", "amazon/chronos-3-mini", "amazon/chronos-3-small", "amazon/chronos-t5-tiny"]
SEEDS = (1, 2, 3)
torch.set_num_threads(4)

# name -> keyword arguments of the learner
VARIANTS = {
    "default": {},
    "no boost": {"on_drift": ("clear_replay",)},
    "head only (no LoRA)": {"adapter": None},
    "no drift actions": {"on_drift": ()},
    "no gradient clipping": {"gradient_clip": None},
    # Candidate fixes, tried here by patching the learner before any was put in the library ("patch").
    "boost the head only": {"patch": "head_boost"},
    "head first (LoRA frozen in the window)": {"patch": "head_first"},
    "clip head and LoRA separately": {"patch": "group_clip"},
    "reset the head": {"on_drift": ("clear_replay", "reset_head", "boost_learning_rate")},
    "LoRA rate 1e-5": {"learning_rate": 1e-5},
}


def patch(learner, name):
    groups, base = learner._optimizer.param_groups, learner._base_lrs
    if name == "head_boost":
        learner._set_boost = lambda factor: groups[0].__setitem__("lr", base[0] * factor)
    elif name == "head_first":
        def set_boost(factor):
            groups[0]["lr"] = base[0] * factor
            groups[1]["lr"] = base[1] if factor == 1.0 else 0.0
        learner._set_boost = set_boost
    elif name == "group_clip":
        original, head = learner._move_weights, list(learner._head.parameters())
        lora = [p for p in learner._trainable if all(p is not h for h in head)]

        def move():
            if learner.gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(head, learner.gradient_clip)
                torch.nn.utils.clip_grad_norm_(lora, learner.gradient_clip)
            original()
        learner._move_weights = move
if os.environ.get("VARIANTS"):
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in os.environ["VARIANTS"].split(";")}
    VARIANTS.update(json.loads(os.environ.get("EXTRA", "{}")))


def run(model_id, options, seed):
    X, y, changes = make_stream("abrupt", seed=seed)
    kwargs = {"adapter": LoRA(rank=8, alpha=16), "seed": seed, **options}
    patched = kwargs.pop("patch", None)
    if "on_drift" in kwargs:
        kwargs["on_drift"] = tuple(kwargs["on_drift"])
    learner = DriftAwareFoundationLearner(
        NumpyStream(X, y).get_schema(), FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE),
        ADWIN(), "continuous", **kwargs)
    if patched:
        patch(learner, patched)
    hits, trace, updates = np.empty(len(y), dtype=bool), [], 0
    for i, instance in enumerate(NumpyStream(X, y)):
        hits[i] = learner.predict(instance) == instance.y_index
        learner.train(instance)
        t = learner.telemetry
        if t["updates"] != updates:
            updates = t["updates"]
            trace.append([i + 1, t["last_loss"], t["last_gradient_norm"], t["last_update_norm"],
                          float(learner._pooled.abs().sum(dim=1).mean()), [g["lr"] for g in learner._optimizer.param_groups]])
    c = changes[0]
    return {"accuracy": 100 * float(hits.mean()), "before_drift_500": 100 * float(hits[c - 500:c].mean()),
            "after_drift_500": 100 * float(hits[c:c + 500].mean()), "last_500": 100 * float(hits[-500:].mean()),
            "per_100": (100 * hits.reshape(-1, 100).mean(axis=1)).round(0).tolist(),
            "drifts": [e["instance"] for e in learner.events], "head_learning_rate": learner.telemetry["head_learning_rate"],
            "max_loss": max(t[1] for t in trace), "trace": trace}


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__}
    for model_id in MODELS:
        for name, options in VARIANTS.items():
            for seed in SEEDS:
                key = f"{model_id} | {name} | {seed}"
                if key in results:
                    continue
                results[key] = r = run(model_id, options, seed)
                print(key, {k: v for k, v in r.items() if k not in ("trace", "per_100")}, flush=True)
                print("   per 100:", " ".join(f"{v:.0f}" for v in r["per_100"]), flush=True)
                json.dump(results, open(OUT, "w"))
