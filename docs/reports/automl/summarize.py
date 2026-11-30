"""Builds results/summary.md from results/raw/*.csv: per experiment and
method, mean accuracy (min-max over runs) and mean wall time for each
library, plus the difference ours - CapyMOA."""
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
out = ["# AutoML comparison: fugaxml vs CapyMOA 0.15.1", "",
       "Accuracy in %, mean over runs (min-max); time = wall seconds of `prequential_evaluation` "
       "(stream reading + test-then-train; model construction excluded), mean over runs.", ""]
for path in sorted((HERE / "raw").glob("exp*.csv")):
    rows = list(csv.DictReader(open(path)))
    g = defaultdict(list)
    order = []
    for r in rows:
        key = (r["method"], r["library"], r["n_jobs"])
        if r["method"] not in order:
            order.append(r["method"])
        g[key].append(r)
    exp = path.stem
    out += [f"## {exp} ({rows[0]['stream']}, {rows[0]['instances']} instances)", "",
            "| method | fugaxml acc | rs time (s) | rs runs | CapyMOA acc | CapyMOA time (s) | CapyMOA runs | diff (pp) | speed-up |",
            "|---|---|---|---|---|---|---|---|---|"]

    def cell(rs):
        a = [float(r["accuracy"]) for r in rs]
        t = [float(r["wall_s"]) for r in rs]
        acc = f"{st.mean(a):.3f}" + (f" ({min(a):.3f}-{max(a):.3f})" if len(a) > 1 else "")
        return acc, st.mean(a), st.mean(t), len(a)

    jobs = sorted({k[2] for k in g if k[1] == "fugaxml"})
    for m in order:
        cap = g.get((m, "capymoa", "1"))
        for j in jobs or ["1"]:
            ours = g.get((m, "fugaxml", j))
            if not ours and not cap:
                continue
            label = m if j == "1" else f"{m} (n_jobs={j})"
            if not ours and j != "1":
                continue
            o = cell(ours) if ours else ("-", None, None, 0)
            c = cell(cap) if cap else ("-", None, None, 0)
            diff = f"{o[1] - c[1]:+.3f}" if o[1] is not None and c[1] is not None else "-"
            sp = f"{c[2] / o[2]:.0f}x" if o[2] and c[2] else "-"
            out.append(f"| {label} | {o[0]} | {o[2]:.3f} | {o[3]} | {c[0]} | " if o[2] is not None else f"| {label} | - | - | 0 | {c[0]} | ")
            out[-1] += (f"{c[2]:.3f} | {c[3]} | {diff} | {sp} |" if c[2] is not None else "- | 0 | - | - |")
    out.append("")
(HERE / "summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
