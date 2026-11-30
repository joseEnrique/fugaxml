"""Mean ± std over seeds of every CSV written by compare.py (markdown on stdout)."""
import csv
import glob
import os
from collections import defaultdict

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
better_high = {"accuracy": True, "kappa": True, "r2": True, "rmse": False}
for path in sorted(glob.glob(os.path.join(here, "*.csv"))):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        continue
    groups = defaultdict(list)
    for r in rows:
        groups[(r["algo"], r["dataset"], r["n"], r["metric"])].append(r)
    print(f"\n### {os.path.basename(path)}\n")
    print("| algo | data set | rows | metric | fugaxml | CapyMOA | seeds | verdict | time ours (s) | time CapyMOA (s) | identical preds |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for (algo, d, n, m), rs in groups.items():
        if any(r["capymoa"].startswith("FAILED") for r in rs):
            o = np.array([float(r["fugaxml"]) for r in rs])
            print(f"| {algo} | {d} | {n} | {m} | {o.mean():.4f} ± {o.std(ddof=1) if len(o) > 1 else 0:.4f} | fails ({rs[0]['capymoa'][8:60]}) | {len(rs)} | – | | | |")
            continue
        o = np.array([float(r["fugaxml"]) for r in rs])
        t = np.array([float(r["capymoa"]) for r in rs])
        to = np.mean([float(r["time_fugaxml_s"]) for r in rs])
        tt = np.mean([float(r["time_capymoa_s"]) for r in rs])
        same = np.mean([float(r["identical_predictions"] or "nan") for r in rs])
        fmt = lambda a: f"{a.mean():.4f}" + (f" ± {a.std(ddof=1):.4f}" if len(a) > 1 else "")  # noqa: E731
        hi = better_high[m]
        diff = o.mean() - t.mean()
        verdict = "better" if (diff > 0) == hi and diff != 0 else ("equal" if diff == 0 else "worse")
        print(f"| {algo} | {d} | {n} | {m} | {fmt(o)} | {fmt(t)} | {len(rs)} | {verdict} | {to:.2f} | {tt:.2f} | {same:.3f} |")
