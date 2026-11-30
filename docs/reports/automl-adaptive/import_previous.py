"""Imports the CapyMOA rows already measured on this machine by the first
AutoML block (docs/reports/automl/raw/exp*.csv, same files, same settings)
into raw/<exp>.csv, so that CapyMOA's 45 minutes are not re-run:

  exp2 -> elec20k_ht75     SuccessiveHalving, Bandit
  exp1 -> elec20k_ht75     AutoClass over KNN/HAT/HT (method "AutoClass[KNN,HAT,HT]"; both libraries)
  exp3 -> elec8k_mixed14   AutoClass, SuccessiveHalving, SuccessiveHalving_bs, Bandit
  exp4 -> sea_mixed14      AutoClass, SuccessiveHalving, SuccessiveHalving_bs, Bandit
"""
import csv
import os
from pathlib import Path

from common import R, RAW, append

SRC = Path(os.environ.get("AUTOML_RAW", R / "docs/reports/automl/raw"))
MAP = {
    "exp2": ("elec20k_ht75", {"SuccessiveHalving": "SuccessiveHalving", "Bandit": "Bandit"}, {"capymoa"}),
    "exp1": ("elec20k_ht75", {"AutoClass": "AutoClass[KNN,HAT,HT]"}, {"capymoa", "fugaxml"}),
    "exp3": ("elec8k_mixed14", {"AutoClass": "AutoClass", "SuccessiveHalving": "SuccessiveHalving",
                                "SuccessiveHalving_baseseeds": "SuccessiveHalving_bs", "Bandit": "Bandit"}, {"capymoa"}),
    "exp4": ("sea_mixed14", {"AutoClass": "AutoClass", "SuccessiveHalving": "SuccessiveHalving",
                             "SuccessiveHalving_baseseeds": "SuccessiveHalving_bs", "Bandit": "Bandit"}, {"capymoa"}),
}

for src, (exp, methods, libs) in MAP.items():
    rows = []
    for r in csv.DictReader(open(SRC / f"{src}.csv")):
        if r["library"] in libs and r["method"] in methods and (r["library"] == "capymoa" or r["n_jobs"] == "1"):
            rows.append(dict(experiment=exp, stream=r["stream"], method=methods[r["method"]], library=r["library"],
                             seed=r["seed"], instances=r["instances"], metric="accuracy", value=r["accuracy"],
                             wall_s=r["wall_s"], cpu_s=r["cpu_s"], n_jobs=r["n_jobs"],
                             note=f"imported from docs/reports/automl/raw/{src}.csv {r['note']}".strip()))
    append(RAW / f"{exp}.csv", rows)
    print(exp, src, len(rows))
