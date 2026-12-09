"""Foundation learners on real time series (docs/reports/2026-12-09-foundation-real-data.md).

    python docs/reports/foundation/bench_real.py [device] [dataset ...]

Datasets come from the UCR archive (timeseriesclassification.com) and are
downloaded into .scratch/ucr next to this file; they are not redistributed
here. Each stream is the training and test parts together, shuffled with the
seed and cut to N series. Two scenarios: "stationary" (the shuffled stream)
and "label_swap" (from the middle on, class k is labelled k + 1: an abrupt
real-concept drift on real inputs). Writes one file per dataset in .scratch
and joins those present into results_real.json.
"""
import glob
import io
import json
import os
import sys
import urllib.request
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_adapt  # noqa: E402
from bench import online  # noqa: E402

from fugaxml.classifier import AdaptiveRandomForestClassifier, NaiveBayes  # noqa: E402
from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

DATASETS = ["ECG5000", "ElectricDevices", "FordA", "Wafer", "Crop"]
N, SEEDS, RECOVERY = 5000, (1, 2, 3), 500
DATA = os.path.join(HERE, ".scratch", "ucr")
ARGS = sys.argv[1:]
DEVICE = ARGS[0] if ARGS else "cuda"
torch.set_num_threads(2)


def load(name):
    """All series of a dataset: (values, labels as 0..k-1)."""
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name + ".zip")
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip", path)
    with zipfile.ZipFile(path) as z:
        table = np.concatenate([np.loadtxt(io.BytesIO(z.read(f"{name}_{part}.txt"))) for part in ("TRAIN", "TEST")])
    assert np.isfinite(table).all(), f"{name} has missing values"
    return table[:, 1:], np.unique(table[:, 0], return_inverse=True)[1]


def stream(X, y, seed, scenario):
    order = np.random.default_rng(seed).permutation(len(y))[:N]
    X, y = X[order], np.unique(y[order], return_inverse=True)[1]
    if scenario == "label_swap":
        y[N // 2:] = (y[N // 2:] + 1) % (y.max() + 1)
    return np.ascontiguousarray(X), y.astype(np.int64)


def score(hits, scenario):
    out = {"accuracy": 100 * float(np.mean(hits))}
    if scenario == "label_swap":
        out["after_drift"] = 100 * float(np.mean(hits[N // 2:N // 2 + RECOVERY]))
    return out


def run(name):
    X_all, y_all = load(name)
    encoder = FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch", device=DEVICE)
    bench_adapt.model = lambda: FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch", device=DEVICE)
    lora = dict(adapter=LoRA(rank=8, alpha=16), learning_rate=1e-3)  # the settings of the synthetic report, not tuned here
    info = {"series": len(y_all), "length": X_all.shape[1], "classes": int(y_all.max() + 1), "runs": []}
    for scenario in ("stationary", "label_swap"):
        for seed in SEEDS:
            X, y = stream(X_all, y_all, seed, scenario)
            schema = NumpyStream(X, y).get_schema()
            E = encoder.embed(X)  # each row on its own, so this equals embedding instance by instance
            rows = {"majority class share": {"accuracy": 100 * float(np.bincount(y[:N // 2]).max() / (N // 2))}}
            for label, features, learner, params in [
                ("raw series + ARF", X, AdaptiveRandomForestClassifier, {"ensemble_size": 10}),
                ("frozen encoder + Naive Bayes", E, NaiveBayes, {}),
                ("frozen encoder + ARF", E, AdaptiveRandomForestClassifier, {"ensemble_size": 10}),
            ]:
                rows[label] = score(online(features, y, learner, **params)[0] == y, scenario)
            for label, build in [
                ("linear head", lambda: OnlineAdapterLearner(schema, bench_adapt.model(), replay_buffer_size=0)),
                ("LoRA", lambda: OnlineAdapterLearner(schema, bench_adapt.model(), replay_buffer_size=0, **lora)),
                ("LoRA + replay", lambda: OnlineAdapterLearner(schema, bench_adapt.model(), **lora)),
                ("drift-aware LoRA, continuous", lambda: DriftAwareFoundationLearner(schema, bench_adapt.model(), ADWIN(), "continuous", **lora)),
            ]:
                learner = build()
                rows[label] = score(bench_adapt.prequential(learner, X, y)[0], scenario)
                rows[label]["drifts"] = learner.telemetry.get("drifts")
            info["runs"].append({"scenario": scenario, "seed": seed, "results": rows})
            print(f"{name} {scenario} seed {seed}: " + "  ".join(f"{k} {v['accuracy']:.1f}" for k, v in rows.items()), flush=True)
    json.dump(info, open(os.path.join(DATA, f"result.{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    for dataset in ARGS[1:] or DATASETS:
        run(dataset)
    merged = {os.path.basename(p).split(".")[1]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(DATA, "result.*.json")))}
    json.dump({"n": N, "seeds": SEEDS, "torch": torch.__version__, "datasets": merged}, open(os.path.join(HERE, "results_real.json"), "w"), indent=1)
