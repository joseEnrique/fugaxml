import sys, importlib
import numpy as np
sys.path.insert(0, "python/tests")
import test_knn as t
import fugaxml.classifier as rc, fugaxml.stream as rst
cap = {n: importlib.import_module(f"capymoa.{n}") for n in ("stream", "classifier")}
for recalc, dec in [(False, 2), (False, 1), (True, 2)]:
    X, y = t.drift_xy(1600, decimals=dec)
    kw = dict(k=3, limit=150, min_stm_size=10, relative_ltm_size=0.4, recalculate_stm_error=recalc)
    th = []
    for _ in range(3):
        s = cap["stream"].NumpyStream(X, y)
        th.append((t.predictions(s, cap["classifier"].SAMkNN(s.get_schema(), **kw)) == y).mean())
    ou = [(t.predictions(rst.NumpyStream(X, y), rc.SAMkNN(rst.NumpyStream(X, y).get_schema(), random_seed=sd, **kw)) == y).mean() for sd in (1, 2, 3)]
    print(f"K recalc={recalc} dec={dec} capy {np.mean(th):.4f} {np.round(th,4)} ours {np.mean(ou):.4f} {np.round(ou,4)}", flush=True)
