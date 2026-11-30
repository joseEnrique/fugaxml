"""Streams used by the comparisons of the reg2 block (SOKNL, SOKNLBT, ShrubsRegressor).

Synthetic streams come from python/tests/test_regtree.py (`make_stream`) plus a
Friedman #1 stream; `fried` and `bike` are CapyMOA's data sets, downloaded into
results/data/ by capymoa.datasets (Fried: first 20 000 rows of 40 768).
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python", "tests"))
from test_regtree import make_stream  # noqa: E402

N = 10_000


def friedman(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 10))
    y = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4] + rng.normal(size=n)
    return X, y


def capymoa_dataset(name, limit=None):
    cache = os.path.join(HERE, "data", f"{name}.npz")
    if not os.path.exists(cache):
        import capymoa.datasets as d
        s = getattr(d, {"fried": "Fried", "bike": "Bike"}[name])(directory=os.path.join(HERE, "data"))
        X, y = [], []
        while s.has_more_instances():
            i = s.next_instance()
            X.append(np.array(i.x, dtype=float)); y.append(float(i.y_value))
        np.savez(cache, X=np.array(X), y=np.array(y))
    z = np.load(cache)
    X, y = z["X"], z["y"]
    if limit:
        X, y = X[:limit], y[:limit]
    return np.ascontiguousarray(X), np.ascontiguousarray(y)


def get(name):
    if name == "friedman":
        return friedman(N)
    if name == "fried":
        return capymoa_dataset("fried", 20_000)
    if name == "bike":
        return capymoa_dataset("bike")
    return make_stream(name, N, 0)


ALL = ["linear", "nonlinear", "friedman", "abrupt", "abrupt_up", "recurring", "fried", "bike"]
