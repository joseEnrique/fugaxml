"""Block route of the three forests with their defaults: time and equality of scores by number of threads."""
import sys, time
import numpy as np
from fugaxml import anomaly
from fugaxml.stream import Schema
d, n = 10, 4000
X = np.random.default_rng(0).random((n, d)); schema = Schema([f"f{i}" for i in range(d)], ["0", "1"])
jobs = [None] + ([2, 4, 8] if "jobs" in sys.argv else [])
for name in ("RobustRandomCutForest", "StreamingIsolationForest", "StreamRHF"):
    ref = None
    for j in jobs:
        m = getattr(anomaly, name)(schema, **({"number_of_jobs": j} if j else {}))
        t = time.perf_counter(); s = m.native.score_then_learn(X); t = 1e6 * (time.perf_counter() - t) / n
        ref = s if ref is None else ref
        print(f"{name:26} jobs={j or 1}  {t:8.1f} us/instance  {'same' if np.array_equal(ref, s) else 'DIFFERENT'}")
