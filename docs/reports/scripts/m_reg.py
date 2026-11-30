import sys, importlib
sys.path.insert(0, "python/tests")
import test_regtree as t
cap = {n: importlib.import_module(f"capymoa.{n}") for n in ("stream", "regressor", "evaluation")}
for i, (cls, stream, kw) in enumerate(t.IDENTICAL):
    X, y = t.make_stream(stream, 9000)
    th, _ = t.run_capymoa(cap, cls, X, y, **kw)
    ou, _ = t.run_ours(cls, X, y, **kw)
    print(f"T{i} {cls} {stream} {sorted(kw)[:3]} capy {th.cumulative.rmse():.4f} ours {ou.cumulative.rmse():.4f} ratio {ou.cumulative.rmse()/th.cumulative.rmse():.4f}", flush=True)
for stream, kw in [] and [("nonlinear", {}), ("abrupt_up", {}), ("abrupt", {"max_features": 2, "lambda_param": 3.0}),
                   ("recurring", {"disable_background_learner": True}), ("abrupt_up", {"disable_drift_detection": True, "max_features": "sqrt"})]:
    X, y = t.make_stream(stream, 4000)
    r = []
    for seed in (1, 2):
        th, _ = t.run_capymoa(cap, "AdaptiveRandomForestRegressor", X, y, ensemble_size=10, random_seed=seed, **kw)
        ou, _ = t.run_ours("AdaptiveRandomForestRegressor", X, y, ensemble_size=10, random_seed=seed, **kw)
        r.append((th.cumulative.rmse(), ou.cumulative.rmse()))
    c = sum(a for a, _ in r) / 2; o = sum(b for _, b in r) / 2
    print(f"F {stream} {kw} capy {c:.4f} ours {o:.4f} ratio {o/c:.4f}", flush=True)
