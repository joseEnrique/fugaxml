"""Port check: fugaxml ShrubsRegressor vs CapyMOA's code with its three
defects patched (results/shrubs_reference.py).

Our learner optimises the weights on targets mapped to [0, 1] with the min
and max seen so far; here every stream gets targets already in [0, 1] whose
first two rows are the maximum (1) and the minimum (0), so that mapping is
the identity and both run the same algorithm.

A. One attribute (no ties between attributes are possible): predictions must
   agree to 1e-5 relative (CapyMOA keeps tree outputs in float32).
B. Several attributes: scikit-learn breaks ties between equally good cuts
   (very common in nodes of 2-3 samples) with its own random attribute order,
   we with ours, so single runs diverge after a few instances; compared as
   randomised algorithms, mean and spread of the RMSE over 5 seeds
   (sk_dt random_state = seed on both sides).
Writes results/shrubs_port_check.csv.
"""
import csv, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import streams
from shrubs_reference import FixedShrubsRegressor
from capymoa.stream import NumpyStream
from capymoa.evaluation import prequential_evaluation
from sklearn.tree import DecisionTreeRegressor
import fugaxml.regressor as rr
from fugaxml.stream import NumpyStream as RS
from fugaxml.evaluation import prequential_evaluation as rp

N = int(os.environ.get("PORT_N", 3000))


def prepare(X, y):
    X, y = X[:N].copy(), y[:N].copy()
    y = (y - y.min()) / (y.max() - y.min())
    for pos, k in ((0, int(np.argmax(y))), (1, int(np.argmin(y)))):
        X[[pos, k]] = X[[k, pos]]; y[[pos, k]] = y[[k, pos]]
    return X, y


def both(X, y, seed):
    dt = DecisionTreeRegressor(random_state=seed)
    s = NumpyStream(X, y, target_type="numeric"); t = time.perf_counter()
    r = prequential_evaluation(s, FixedShrubsRegressor(s.get_schema(), sk_dt=dt), store_predictions=True); tr = time.perf_counter() - t
    s2 = RS(X, y, target_type="numeric"); t = time.perf_counter()
    o = rp(s2, rr.ShrubsRegressor(s2.get_schema(), sk_dt=dt), store_predictions=True); to = time.perf_counter() - t
    return o, r, to, tr


rows = []
rng = np.random.default_rng(0)
x1 = rng.uniform(-3, 3, size=(N, 1))
one = {"one_attr_sin": (x1, np.sin(2 * x1[:, 0]) * 5 + rng.normal(size=N) * 0.3),
       "one_attr_step": (x1, np.where(x1[:, 0] > 0.5, 4.0, 1.0) + rng.normal(size=N) * 0.1)}
for name, (X, y) in one.items():
    X, y = prepare(X, y)
    o, r, to, tr = both(X, y, 1234)
    po, pr = np.asarray(o.predictions(), float), np.asarray(r.predictions(), float)
    d = np.abs(po - pr); tol = 1e-5 * np.maximum(1.0, np.abs(pr))
    rows.append(dict(part="A", stream=name, n=N, seeds=1, rmse_ours=o.cumulative.rmse(), rmse_reference=r.cumulative.rmse(),
                     sd_ours=0, sd_reference=0, equal_share=float(np.mean(d <= tol)), max_abs_diff=float(d.max())))
    print(rows[-1], flush=True)
for name in streams.ALL:
    X, y = prepare(*streams.get(name))
    ro, rr_ = [], []
    for seed in range(1, 6):
        o, r, _, _ = both(X, y, seed)
        ro.append(o.cumulative.rmse()); rr_.append(r.cumulative.rmse())
    rows.append(dict(part="B", stream=name, n=N, seeds=5, rmse_ours=np.mean(ro), rmse_reference=np.mean(rr_),
                     sd_ours=np.std(ro), sd_reference=np.std(rr_), equal_share="", max_abs_diff=""))
    print(rows[-1], flush=True)
with open(os.path.join(HERE, "shrubs_port_check.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
