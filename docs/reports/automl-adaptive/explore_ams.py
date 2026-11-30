"""Sensitivity sweep of AdaptiveModelSelectionClassifier's settings (fugaxml
only, default candidate seeds, 16 threads): writes raw/explore_ams.csv.

    python explore_ams.py [exp ...]
"""
import itertools
import sys
import time

from common import RAW, append, log
from run_cls import EXPS, ht_grid, mixed14
import fugaxml.automl as automl
import fugaxml.classifier as clf
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import stream_from_file

GRID = {"window_size": [250, 500, 1000, 2000], "top_m": [1, 3, 5], "drift_delta": [0.002, None]}
#: the adaptive default (all 12 policies) is run first, with and without ADWIN.
AUTO = [{"drift_delta": 0.002}, {"drift_delta": None}]

for exp in sys.argv[1:] or list(EXPS):
    path, n, w, pool = EXPS[exp]
    stream = stream_from_file(path)
    schema = stream.get_schema()
    done = set()
    try:
        import csv
        done = {(r["experiment"], r["method"]) for r in csv.DictReader(open(RAW / "explore_ams.csv"))}
    except FileNotFoundError:
        pass
    for kw in AUTO + [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]:
        name = "AMS[" + ",".join(f"{k}={v}" for k, v in kw.items()) + "]"
        if (exp, name) in done:
            continue
        cands = ht_grid(clf, schema) if pool == "ht75" else mixed14(clf, schema)
        m = automl.AdaptiveModelSelectionClassifier(schema=schema, base_classifiers=cands, number_of_jobs=16, **kw)
        r = prequential_evaluation(stream, m, max_instances=n, window_size=w)
        acc = r.cumulative.accuracy()
        info = m.get_model_info()
        log(exp, name, f"{acc:.3f}", info["n_drifts"])
        append(RAW / "explore_ams.csv", [dict(experiment=exp, stream=path.split("/")[-1], method=name,
               library="fugaxml", instances=n, metric="accuracy", value=f"{acc:.4f}",
               wall_s=f"{r['wallclock']:.4f}", cpu_s=f"{r['cpu_time']:.4f}", n_jobs=16,
               note=f"drifts={info['n_drifts']}")])
