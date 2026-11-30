import sys, importlib
sys.path.insert(0, "python/tests")
import test_detectors as t
import fugaxml.drift.detectors as rd
cap = importlib.import_module("capymoa.drift.detectors")
data = t._changing_streams() + [(s, [(3000, .1, .6), (5000, .6, .2), (8000, .2, .05), (10000, .05, .5)]) for s in t._segment_streams()]
for config in t.OPTWIN_CONFIGS:
    o = [t._feed(rd.OPTWIN(**config), s).detection_index for s, _ in data]
    c = [list(t._feed(t._capymoa_optwin(cap, config), s).detection_index) for s, _ in data]
    ch = [x for _, x in data]
    print("O", config, "ours", t._detection_quality(o, ch, None), "capy", t._detection_quality(c, ch, None), "identical", sum(a == b for a, b in zip(o, c)), "/", len(o), flush=True)
