"""Minimal end-to-end example of the Python API.

    python python/examples/quickstart.py
"""
import numpy as np

import fugaxml as fx

rng = np.random.default_rng(0)

# A stream with an abrupt concept drift half-way: 3 features, 2 classes.
n = 40_000
X = rng.uniform(0, 10, size=(n, 3))          # float64, C-contiguous
y = (X[:, 0] + X[:, 1] <= 8).astype(np.uint32)
y[n // 2:] ^= 1

models = {
    "NaiveBayes": fx.NaiveBayes(3, 2),
    "HoeffdingTree": fx.HoeffdingTree(3, 2, grace_period=200, leaf_prediction="nba"),
    "OzaBag(10)": fx.OzaBag(3, 2, n_models=10, seed=1),
    "ARF(30)": fx.AdaptiveRandomForest(3, 2, n_models=30, seed=1, n_jobs=1),
}
print(f"{'model':<14} {'accuracy':>8} {'macro-F1':>8} {'logloss':>8} {'inst/s':>10}  accuracy per 5k window")
for name, model in models.items():
    # predict -> score -> train for every row, entirely inside Rust
    r = model.prequential(X, y, window_size=5_000)
    windows = " ".join(f"{w['accuracy']:.2f}" for w in r["windows"])
    print(f"{name:<14} {r['accuracy']:8.4f} {r['macro_f1']:8.4f} {r['log_loss']:8.4f} {r['instances_per_second']:10,.0f}  {windows}")

arf = models["ARF(30)"]
print(f"\nARF: {arf.n_drifts} tree replacements, {arf.n_warnings} warnings, {arf.model_bytes / 1e6:.1f} MB")

# Single-sample API and array prediction.
tree = fx.HoeffdingTree(3, 2)
for i in range(2_000):
    tree.learn_one(X[i], int(y[i]))
print("predict_one:", tree.predict_one(X[0]), " predict_proba_one:", tree.predict_proba_one(X[0]).round(3))
print("predict(X[:5]):", tree.predict(X[:5]))

# Feeding the stream in blocks with one evaluator gives the same result as one call.
ev = fx.PrequentialEvaluator(n_classes=2, window_size=5_000)
model = fx.HoeffdingTree(3, 2)
for start in range(0, n, 4_096):
    ev.process(model, X[start:start + 4_096], y[start:start + 4_096])
print(f"blocks: accuracy {ev.accuracy:.4f} over {ev.instances} instances")

# ADWIN on a stream of 0/1 errors.
adwin = fx.Adwin(delta=0.002)
errors = np.concatenate([rng.random(3_000) < 0.1, rng.random(3_000) < 0.5]).astype(np.float64)
print("ADWIN detections at:", adwin.update_many(errors).tolist(), "window:", adwin.width)
