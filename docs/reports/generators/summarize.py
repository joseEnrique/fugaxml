"""Summarise generators_raw.csv into generators_summary.md (one row per config).

Columns: mean over seeds (± sd) of ours / CapyMOA; KS and class-mean gaps are
shown next to CapyMOA's own seed-to-seed baseline. Accuracy differences are
tested with Welch's t over the 5 seeds.
"""
import csv
import os
from collections import defaultdict

import numpy as np
from scipy.stats import ttest_ind

HERE = os.path.dirname(__file__)
data = defaultdict(lambda: defaultdict(list))
order = []
with open(os.path.join(HERE, "generators_raw.csv")) as f:
    for r in csv.DictReader(f):
        if r["config"] not in order:
            order.append(r["config"])
        data[r["config"]][r["metric"]].append(r)


def col(rows, key):
    return np.array([float(r[key]) for r in rows if r[key] != ""])


def ms(v, d=2):
    return f"{v.mean():.{d}f}±{v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


lines = [
    "| config | schema | KS max ours-vs-capy | KS max capy-vs-capy (baseline) | class-mean gap ours / baseline | prior class 0 ours / capy | metric | ours | CapyMOA | Welch p |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for cfg in order:
    m = data[cfg]
    schema = "equal" if all(float(r["capymoa"]) == 1 for r in m["schema_equal"]) else "DIFFERENT"
    ks_o, ks_b = col(m["ks_max"], "ours"), col(m["ks_max"], "baseline")
    ks_o_s, ks_b_s = ms(ks_o, 3), ms(ks_b, 3)
    if "ks_hvalue" in m:
        # MOA clips perturbed house values to 135000 (a defect we do not copy):
        # also show the KS maximum over the other eight attributes.
        feats = [k for k in m if k.startswith("ks_") and k not in ("ks_max", "ks_max_self", "ks_hvalue", "ks_target")]
        o = np.max([col(m[k], "ours") for k in feats], axis=0)
        b = np.max([col(m[k], "baseline") for k in feats], axis=0)
        ks_o_s += f" (excl. hvalue {ms(o, 3)})"
        ks_b_s += f" (excl. hvalue {ms(b, 3)})"
    if "cmean_max" in m:
        cg = f"{ms(col(m['cmean_max'], 'ours'), 3)} / {ms(col(m['cmean_max'], 'baseline'), 3)}"
        pr = f"{ms(col(m['prior_0'], 'ours'), 3)} / {ms(col(m['prior_0'], 'capymoa'), 3)}"
        metrics = ["acc_rs_nb", "acc_rs_ht", "acc_capy_ht"]
    else:
        cg = "-"
        pr = f"target mean {ms(col(m['target_mean'], 'ours'), 1)} / {ms(col(m['target_mean'], 'capymoa'), 1)}"
        metrics = ["rmse_rs_fimtdd", "rmse_capy_fimtdd", "r2_rs_fimtdd", "r2_capy_fimtdd"]
    for i, met in enumerate(metrics):
        a, b = col(m[met], "ours"), col(m[met], "capymoa")
        p = ttest_ind(a, b, equal_var=False).pvalue if a.std() + b.std() > 0 else (1.0 if a.mean() == b.mean() else 0.0)
        head = [cfg, schema, ks_o_s, ks_b_s, cg, pr] if i == 0 else ["", "", "", "", "", ""]
        lines.append("| " + " | ".join(head + [met, ms(a), ms(b), f"{p:.2f}"]) + " |")

out = "\n".join(lines) + "\n"
with open(os.path.join(HERE, "generators_summary.md"), "w") as f:
    f.write(out)
print(out)
