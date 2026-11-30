import sys, importlib, numpy as np
sys.path.insert(0, "python/tests")
import test_detectors as t
import fugaxml.drift.detectors as rd
cap = importlib.import_module("capymoa.drift.detectors")
rng = np.random.default_rng(3)
for p in (0.05, 0.3):
    s = (rng.random(60000) < p).astype(float)
    o = t._feed(rd.OPTWIN(), s).detection_index
    c = list(t._feed(t._capymoa_optwin(cap, {}), s).detection_index)
    print("S", p, "ours", len(o), o[:8], "capy", len(c), c[:8], flush=True)
s, ch = t._changing_streams()[0]
o = t._feed(rd.OPTWIN(), s).detection_index
print("C changes", [(c, round(a,2), round(b,2)) for c, a, b in ch])
print("C ours", o)
print("C capy", list(t._feed(t._capymoa_optwin(cap, {}), s).detection_index))
