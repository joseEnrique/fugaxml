import sys, importlib, numpy as np
sys.path.insert(0, "python/tests")
import test_anomaly as t
import fugaxml as rs
from fugaxml.stream import NumpyStream
cap = {n: importlib.import_module(f"capymoa.{n}") for n in ("stream", "anomaly", "evaluation")}
for trees, n, seeds in [(5, 250, range(1, 11)), (25, 600, range(1, 6))]:
    t.SMALL["StreamRHF"] = (dict(num_trees=trees), "random_seed", 1.0, 1)
    rows = []
    for seed in seeds:
        X, l = t._anomaly_data(seed, n=n, kind="wide")
        a = t._capymoa_scores(cap, "StreamRHF", X, l, seed)
        b = t._make("StreamRHF", NumpyStream(X, l).get_schema(), seed).native.score_then_learn(X)
        sk = 100; ll = l[sk:].astype(np.uint32)
        rows.append((rs.auc(a[sk:], ll), rs.auc(b[sk:], ll)))
    r = np.array(rows)
    print(f"R trees={trees} n={n}: capy {r[:,0].mean():.4f} ours {r[:,1].mean():.4f} sd_diff {np.std(r[:,1]-r[:,0], ddof=1):.4f}", flush=True)
