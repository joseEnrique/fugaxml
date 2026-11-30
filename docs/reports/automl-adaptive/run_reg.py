"""Regression experiments of automl2 (fugaxml only: CapyMOA has no
regression AutoML). SuccessiveHalvingRegressor, BanditRegressor and
AdaptiveModelSelectionRegressor against every single regressor of the pool.
Appends rows to raw/reg_<exp>.csv: one row per method x seed x evaluation
metric (rmse, mae, r2), with the wall time of the prequential run.

    python run_reg.py <exp> [--seeds 5] [--jobs 1] [--only m1,m2] [--select rmse]

Streams (rows; seed s = data seed and random_seed of the randomised candidates):
  friedman        Friedman #1 (5 relevant + 5 irrelevant features, noise sd 1), stationary, 20000
  friedman_drift  Friedman #1, abrupt global drift at 7000 (the relevant features are permuted)
                  and gradual drift (width 2000) back to a third function at 14000, 20000
  linear_abrupt   y = w.x + noise, 10 features, w redrawn abruptly at 7000 and 14000, 20000
  hyperplane      fugaxml HyperPlaneRegression (10 attributes, 2 drifting, magnitude 0.001), 20000

Pool (10 regressors): FIMTDD grace 50 / 200, KNNRegressor k 3 / 10 / 30,
SGDRegressor, AdaptiveRandomForestRegressor 10 / 30 trees, SOKNL 10 trees,
PassiveAggressiveRegressor.
"""
from __future__ import annotations

import argparse

import numpy as np

from common import RAW, append, log
import fugaxml.automl as automl
import fugaxml.regressor as reg
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import NumpyStream
from fugaxml.stream.generator import HyperPlaneRegression

N = 20000


def friedman_fn(X, perm):
    Z = X[:, perm]
    return 10 * np.sin(np.pi * Z[:, 0] * Z[:, 1]) + 20 * (Z[:, 2] - 0.5) ** 2 + 10 * Z[:, 3] + 5 * Z[:, 4]


def make_stream(exp, seed):
    rng = np.random.default_rng(seed)
    if exp == "hyperplane":
        return HyperPlaneRegression(instance_random_seed=seed, number_of_attributes=10,
                                    number_of_drifting_attributes=2, magnitude_of_change=0.001)
    X = rng.random((N, 10))
    if exp == "friedman":
        y = friedman_fn(X, [0, 1, 2, 3, 4])
    elif exp == "friedman_drift":
        a, b, c = friedman_fn(X, [0, 1, 2, 3, 4]), friedman_fn(X, [3, 4, 0, 1, 2]), friedman_fn(X, [5, 6, 7, 8, 9])
        t = np.arange(N)
        y = np.where(t < 7000, a, b)
        p = 1.0 / (1.0 + np.exp(-4.0 * (t - 14000) / 2000))  # gradual: probability of the new concept
        y = np.where(rng.random(N) < p, c, y)
    elif exp == "linear_abrupt":
        W = rng.normal(size=(3, 10))
        seg = np.minimum(np.arange(N) // 7000, 2)
        y = np.einsum("ij,ij->i", X, W[seg]) * 10
    else:
        raise SystemExit(f"unknown experiment {exp}")
    y = y + rng.normal(size=N)
    return NumpyStream(X, y, target_type="numeric", dataset_name=exp)


NAMES = ["FIMTDD(g=50)", "FIMTDD(g=200)", "KNN(k=3)", "KNN(k=10)", "KNN(k=30)", "SGD", "ARF(10)", "ARF(30)",
         "SOKNL(10)", "PA"]


def pool(schema, seed):
    return [
        reg.FIMTDD(schema=schema, grace_period=50),
        reg.FIMTDD(schema=schema, grace_period=200),
        reg.KNNRegressor(schema=schema, k=3),
        reg.KNNRegressor(schema=schema, k=10),
        reg.KNNRegressor(schema=schema, k=30),
        reg.SGDRegressor(schema=schema),
        reg.AdaptiveRandomForestRegressor(schema=schema, ensemble_size=10, random_seed=seed),
        reg.AdaptiveRandomForestRegressor(schema=schema, ensemble_size=30, random_seed=seed),
        reg.SOKNL(schema=schema, ensemble_size=10, random_seed=seed),
        reg.PassiveAggressiveRegressor(schema=schema),
    ]


AMS_VARIANTS = {
    "AMS": {},
    "AMS_reset2": {"reset_worst": 2},
    "AMS_nodrift": {"drift_delta": None},
    "AMS_w1000_m1": {"window_size": 1000, "top_m": 1},
    "AMS_w500_m3": {"window_size": 500, "top_m": 3},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--select", default="rmse", help="selection metric of the AutoML methods")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    only = [s for s in a.only.split(",") if s]
    out = RAW / f"reg_{a.exp}{a.tag}.csv"
    sel = a.select
    suffix = "" if sel == "rmse" else f"[{sel}]"

    def wanted(m):
        return not only or any(m == o or (o.endswith("*") and m.startswith(o[:-1])) for o in only)

    for seed in range(1, a.seeds + 1):
        stream = make_stream(a.exp, seed)
        schema = stream.get_schema()

        def record(method, make, note=""):
            if not wanted(method):
                return
            learner = make()
            r = prequential_evaluation(stream, learner, max_instances=N, window_size=N // 10)
            c = r.cumulative
            vals = {"rmse": c.rmse(), "mae": c.mae(), "r2": c.r2()}
            extra = ""
            if hasattr(learner, "get_model_info") and "n_drifts" in learner.get_model_info():
                info = learner.get_model_info()
                extra = f"drifts={info['n_drifts']} chosen={info['chosen_policy']}"
            log(f"{a.exp} seed={seed} {method} rmse={vals['rmse']:.4f} wall={r['wallclock']:.3f}s {extra}")
            append(out, [dict(experiment=a.exp, stream=a.exp, method=method, library="fugaxml", seed=seed,
                              instances=N, metric=k, value=f"{v:.6f}", wall_s=f"{r['wallclock']:.4f}",
                              cpu_s=f"{r['cpu_time']:.4f}", n_jobs=a.jobs, note=(note + " " + extra).strip())
                         for k, v in vals.items()])

        jk = {"number_of_jobs": a.jobs}
        record("SuccessiveHalving" + suffix, lambda: automl.SuccessiveHalvingRegressor(
            schema=schema, base_regressors=pool(schema, seed), budget=2 * N, eta=2.0, min_models=1, metric=sel, **jk),
            "budget 2n, eta 2")
        record("Bandit" + suffix, lambda: automl.BanditRegressor(
            schema=schema, base_regressors=pool(schema, seed), random_seed=seed, metric=sel,
            policy=automl.EpsilonGreedy(epsilon=0.1, burn_in=150)), "epsilon 0.1, burn-in 150")
        for name, kw in AMS_VARIANTS.items():
            record(name + suffix, lambda kw=kw: automl.AdaptiveModelSelectionRegressor(
                schema=schema, base_regressors=pool(schema, seed), metric=sel, **kw, **jk))
        if sel == "rmse":
            for i, nm in enumerate(NAMES):
                record(f"single:{nm}", lambda i=i: pool(schema, seed)[i])


if __name__ == "__main__":
    main()
