"""Does the level of each variable, which the models scale away, carry the class?
(docs/reports/2026-12-11-foundation-variates.md, "The level of each variable"):

    python docs/reports/foundation/bench_levels.py DEVICE PAMAP2_DIR OUT.json [model ...]

Data and windows as in bench_source_rates.py (PAMAP2: six accelerometer
variables of 256 values and the 20 heart-rate readings before the end of
the window). The models are frozen: every window is embedded once, each
variable on its own, and a classifier of the library is evaluated
test-then-train on the embeddings, on the embeddings with the mean and the
standard deviation of each variable next to them, and on those means and
deviations alone. Windows shuffled with seeds 1 and 2, the first 5,000.

"statistics in 8 patches" is the recipe of arXiv 2510.26777 (Pre-trained
Forecasting Models: Strong Zero-Shot Feature Extractors for Time Series
Classification): each variable is cut into 8 patches, and the mean, the
standard deviation, the minimum and the maximum of each patch are
concatenated with the embedding.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_source_rates as source  # noqa: E402  (DEVICE, OUT and MODELS from the same arguments)

import fugaxml as fx  # noqa: E402
from fugaxml.foundation import FoundationModel  # noqa: E402

base = source.base
CLASSIFIERS = {"Naive Bayes": lambda n, c: fx.NaiveBayes(n, c), "Hoeffding tree": lambda n, c: fx.HoeffdingTree(n, c),
               "adaptive random forest": lambda n, c: fx.AdaptiveRandomForest(n, c, n_models=10, seed=1)}


def levels(series):
    """(windows, variables, length) -> mean and standard deviation of each variable, side by side."""
    return np.hstack([series.mean(axis=2), series.std(axis=2)])


def patches(series, k=8):
    """(windows, variables, length) -> mean, deviation, minimum and maximum of each of `k` patches of each variable."""
    return np.hstack([f(piece, axis=2) for piece in np.array_split(series, k, axis=2) for f in (np.mean, np.std, np.min, np.max)])


if __name__ == "__main__":
    results = json.load(open(base.OUT)) if os.path.exists(base.OUT) else {"device": base.DEVICE, "torch": torch.__version__}
    motion, beats, held, y_all = source.pamap2(sys.argv[2])
    flat, classes = motion.reshape(len(motion), -1), int(y_all.max()) + 1
    motion_levels, heart_levels = levels(motion), levels(beats[:, None, :])
    motion_patches, heart_patches = patches(motion), patches(beats[:, None, :])
    for model_id in [None] + base.MODELS:
        if model_id is None:
            features = {"levels of motion, no model": motion_levels, "levels of motion and heart rate, no model": np.hstack([motion_levels, heart_levels]),
                        "statistics in 8 patches of motion, no model": motion_patches,
                        "statistics in 8 patches of motion and heart rate, no model": np.hstack([motion_patches, heart_patches])}
        else:
            model = FoundationModel.from_pretrained(model_id, backend="torch", device=base.DEVICE)
            embed = lambda X, variates: np.vstack([model.embed(X[i:i + 64], variates=variates) for i in range(0, len(X), 64)])  # noqa: E731
            e_motion = embed(flat, 6)
            e_heart = embed(np.hstack([flat, beats]), [source.WINDOW] * 6 + [source.BEATS])[:, e_motion.shape[1]:]
            features = {"motion": e_motion, "motion and heart rate": np.hstack([e_motion, e_heart]),
                        "motion, with the level of the heart rate": np.hstack([e_motion, heart_levels]),
                        "motion, with its levels": np.hstack([e_motion, motion_levels]),
                        "motion and heart rate, with their levels": np.hstack([e_motion, e_heart, motion_levels, heart_levels]),
                        "motion, with its statistics in 8 patches": np.hstack([e_motion, motion_patches]),
                        "motion and heart rate, with their statistics in 8 patches": np.hstack([e_motion, e_heart, motion_patches, heart_patches])}
        for seed in (1, 2):
            order = np.random.default_rng(seed).permutation(len(y_all))[:source.N]
            for name, X in features.items():
                for classifier, build in CLASSIFIERS.items():
                    key = f"{model_id or 'no model'} | {name} | {classifier} | {seed}"
                    if key not in results:
                        r = build(X.shape[1], classes).prequential(np.ascontiguousarray(X[order], dtype=np.float64), y_all[order].astype(np.uint32))
                        results[key] = {"accuracy": 100 * r["accuracy"], "features": X.shape[1]}
                        print(key, {k: round(v, 1) for k, v in results[key].items()}, flush=True)
                        json.dump(results, open(base.OUT, "w"), indent=1)
