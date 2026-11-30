"""Diagnosis of the exp4 SuccessiveHalving difference: which candidate each
library ends up predicting with, and the per-candidate accuracies.
Output: raw/diag_exp4_sh.txt"""
import sys
from common import SEA_DRIFT, lib_modules, run
from automl_compare import mixed14
names = ["HT g100 c.001", "HT g100 c.01", "HT g200 c.001", "HT g200 c.01", "KNN k3", "KNN k5", "ARF 60", "ARF 80",
         "HAT g100", "HAT g200", "LB 60", "LB 80", "SRP 60", "SRP 80"]
for lib in ["fugaxml", "capymoa"]:
    clf, automl, sff, _ = lib_modules(lib)
    st = sff(SEA_DRIFT); s = st.get_schema()
    sh = automl.SuccessiveHalvingClassifier(schema=s, base_classifiers=mixed14(clf, s), budget=24000, eta=2.0, min_models=2)
    acc, wall, _ = run(lib, st, sh, 8000, 500)
    info = sh.get_model_info()
    perf = list(info["model_performances"].values()) if lib == "fugaxml" else [m.accuracy() for m in sh.metrics]
    print(lib, f"acc={acc:.3f}", "best:", names[info["best_model_index"]], "rungs", info["current_rung"])
    print("   ", ", ".join(f"{n}={p:.2f}" for n, p in zip(names, perf)))
