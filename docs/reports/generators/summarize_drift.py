"""Summarise drift_raw.csv into drift_summary.md: mean ± sd over 5 seeds."""
import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(__file__)
d = defaultdict(lambda: ([], []))
order = []
with open(os.path.join(HERE, "drift_raw.csv")) as f:
    for r in csv.DictReader(f):
        key = (r["config"], r["learner"], r["metric"])
        if key not in order:
            order.append(key)
        d[key][0].append(float(r["ours"]))
        d[key][1].append(float(r["capymoa"]))
lines = ["| scenario | learner | metric | stream by fugaxml | stream by CapyMOA |", "|---|---|---|---|---|"]
for key in order:
    a, b = np.array(d[key][0]), np.array(d[key][1])
    dec = 3 if key[2].startswith("new_concept") else 1
    lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {a.mean():.{dec}f}±{a.std(ddof=1):.{dec}f} | {b.mean():.{dec}f}±{b.std(ddof=1):.{dec}f} |")
out = "\n".join(lines) + "\n"
open(os.path.join(HERE, "drift_summary.md"), "w").write(out)
print(out)
