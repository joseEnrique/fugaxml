import sys, importlib, numpy as np
sys.path.insert(0, "python/tests")
import test_detectors as t
import fugaxml.drift.detectors as rd
cap = importlib.import_module("capymoa.drift.detectors")
rng = np.random.default_rng(4)
streams = [(rng.random(40000) < p).astype(float) for p in (0.05, 0.1, 0.2, 0.4)]
for config in t.OPTWIN_CONFIGS:
    o = [len(t._feed(rd.OPTWIN(**config), s).detection_index) for s in streams]
    c = [len(t._feed(t._capymoa_optwin(cap, config), s).detection_index) for s in streams]
    print("Z", config, "ours", o, "capy", c, flush=True)
