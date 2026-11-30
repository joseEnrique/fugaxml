"""Reproduces the experiments of CapyMOA's AutoML notebook
(https://capymoa.org/notebooks/automl/automl.html) with CapyMOA and with
fugaxml, on the same data, and appends one row per run to
results/raw/<experiment>.csv.

    python automl_compare.py <exp1|exp1b|exp2|exp3|exp4|exp5> --lib <capymoa|fugaxml> [--runs N] [--jobs J]

Randomised methods: fugaxml runs use random_seed = 0..N-1 (AutoClass) or
1..N (Bandit); CapyMOA's AutoClass and BanditClassifier ignore the seed
(MOA's AutoClass and Python's global `random`), so its N runs are repeated
runs with the same arguments.

Deviations from the notebook, applied to both libraries:
* every selector gets its own freshly built candidate models (the notebook
  passes the same instances to SuccessiveHalving and then to the Bandit, so
  the Bandit continues training models the first run already trained);
* on the SEA drift stream the candidates are built with the stream's schema
  (the notebook builds them with the Electricity schema left in a global).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import json
import tempfile

from common import AGRAWAL_DRIFT, ELEC, ENHANCED, HERE, SEA_DRIFT, SETTINGS, append, lib_modules, log, run


def ht_grid(clf, schema):
    return [
        clf.HoeffdingTree(schema=schema, grace_period=g, confidence=c, tie_threshold=t)
        for g in [50, 100, 200, 300, 400]
        for c in [0.001, 0.01, 0.05, 0.1, 0.2]
        for t in [0.05, 0.1, 0.2]
    ]


def mixed14(clf, schema, seed=None):
    kw = {} if seed is None else {"random_seed": seed}
    m = []
    for g in [100, 200]:
        for c in [0.001, 0.01]:
            m.append(clf.HoeffdingTree(schema=schema, grace_period=g, confidence=c))
    for k in [3, 5]:
        m.append(clf.KNN(schema=schema, k=k))
    for e in [60, 80]:
        m.append(clf.AdaptiveRandomForestClassifier(schema=schema, ensemble_size=e, **kw))
    for g in [100, 200]:
        m.append(clf.HoeffdingAdaptiveTree(schema=schema, grace_period=g))
    for e in [60, 80]:
        m.append(clf.LeveragingBagging(schema=schema, ensemble_size=e, **kw))
    for e in [60, 80]:
        m.append(clf.StreamingRandomPatches(schema=schema, ensemble_size=e, **kw))
    return m


def config_copy(path, **changes):
    cfg = json.load(open(path))
    cfg.update(changes)
    if "drop" in changes:
        cfg["algorithms"] = [a for a in cfg["algorithms"] if a["algorithm"] not in changes["drop"]]
        del cfg["drop"]
    tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)  # temporary copy
    json.dump(cfg, tf)
    tf.close()
    return tf.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--lib", required=True, choices=["capymoa", "fugaxml"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1, help="fugaxml: number_of_jobs / numberOfCores")
    ap.add_argument("--only", default="", help="comma-separated method names")
    a = ap.parse_args()
    lib, exp = a.lib, a.exp
    clf, automl, sff, _ = lib_modules(lib)
    out = Path(os.environ.get("RAW_DIR", HERE / "raw")) / f"{exp}.csv"
    only = set(a.only.split(",")) if a.only else None
    ours = lib == "fugaxml"
    jobs_kw = {"number_of_jobs": a.jobs} if ours else {}

    stream_path, n, w = {
        "exp1": (ELEC, 20000, 2500), "exp1b": (ELEC, 20000, 2500), "exp2": (ELEC, 20000, 2500),
        "exp3": (ELEC, 8000, 2000), "exp4": (SEA_DRIFT, 8000, 500), "exp5": (AGRAWAL_DRIFT, 40000, 4000),
    }[exp]
    stream = sff(stream_path)
    schema = stream.get_schema()
    sname = stream_path.split("/")[-1].removesuffix(".arff")

    def record(method, learner, seed="", note=""):
        if only and method not in only:
            return
        acc, wall, cpu = run(lib, stream, learner, n, w)
        log(f"{exp} {lib} {method} seed={seed} acc={acc:.3f} wall={wall:.3f}s {note}")
        append(out, [dict(experiment=exp, stream=sname, method=method, library=lib, seed=seed, instances=n,
                          accuracy=f"{acc:.4f}", wall_s=f"{wall:.4f}", cpu_s=f"{cpu:.4f}",
                          n_jobs=a.jobs if ours else 1, note=note)])

    def autoclass(cfg, bases, seed):
        if ours:
            cores = config_copy(cfg, numberOfCores=a.jobs) if a.jobs != 1 else cfg
            return automl.AutoClass(schema=schema, random_seed=seed, configuration_json=cores, base_classifiers=bases)
        return automl.AutoClass(schema=schema, configuration_json=cfg, base_classifiers=bases)

    def seeds(base):
        return [base + i for i in range(a.runs)]

    if exp in ("exp1", "exp1b", "exp5"):
        cfg = SETTINGS if exp != "exp1b" else config_copy(SETTINGS, drop=["moa.classifiers.lazy.kNNwithPAWandADWIN"])
        bases = [clf.KNN, clf.HoeffdingAdaptiveTree, clf.HoeffdingTree]
        for s in seeds(0):
            record("AutoClass", autoclass(cfg, bases, s), s if ours else f"run{s}",
                   "" if ours else "seed ignored by MOA")
        if exp != "exp1b":
            for name in ["HoeffdingTree", "HoeffdingAdaptiveTree", "KNN", "NaiveBayes"]:
                record(name, getattr(clf, name)(schema=schema))
    elif exp == "exp2":
        record("SuccessiveHalving", automl.SuccessiveHalvingClassifier(
            schema=schema, base_classifiers=ht_grid(clf, schema), budget=2 * n, eta=2.0, min_models=1, **jobs_kw))
        for s in seeds(1):
            kw = {"random_seed": s} if ours else {}
            record("Bandit", automl.BanditClassifier(schema=schema, base_classifiers=ht_grid(clf, schema),
                   policy=automl.EpsilonGreedy(epsilon=0.1, burn_in=150), **kw), s if ours else f"run{s}",
                   "" if ours else "seed ignored (global random)")
            if ours:
                record("Bandit_burnin2", automl.BanditClassifier(
                    schema=schema, base_classifiers=ht_grid(clf, schema), random_seed=s,
                    policy=automl.EpsilonGreedy(epsilon=0.1, burn_in=2)), s,
                    "burn_in=2 rounds = what CapyMOA's 150 pulls over 75 arms amount to")
        record("HoeffdingTree", clf.HoeffdingTree(schema=schema))
    elif exp in ("exp3", "exp4"):
        budget = n if exp == "exp3" else 3 * n
        bases = [clf.KNN, clf.HoeffdingTree, clf.HoeffdingAdaptiveTree, clf.AdaptiveRandomForestClassifier,
                 clf.LeveragingBagging, clf.StreamingRandomPatches]
        for s in seeds(0):
            record("AutoClass", autoclass(ENHANCED, bases, s), s if ours else f"run{s}",
                   "" if ours else "seed ignored by MOA")
        record("SuccessiveHalving", automl.SuccessiveHalvingClassifier(
            schema=schema, base_classifiers=mixed14(clf, schema), budget=budget, eta=2.0, min_models=2, **jobs_kw))
        for s in seeds(1):
            record("SuccessiveHalving_baseseeds", automl.SuccessiveHalvingClassifier(
                schema=schema, base_classifiers=mixed14(clf, schema, seed=s), budget=budget, eta=2.0, min_models=2,
                **jobs_kw), s, "random_seed of the ARF/LB/SRP candidates")
        for s in seeds(1):
            kw = {"random_seed": s} if ours else {}
            record("Bandit", automl.BanditClassifier(schema=schema, base_classifiers=mixed14(clf, schema),
                   policy=automl.EpsilonGreedy(epsilon=0.3, burn_in=150), **kw), s if ours else f"run{s}",
                   "" if ours else "seed ignored (global random)")
        for name, cls in [("HoeffdingTree", clf.HoeffdingTree), ("KNN", clf.KNN),
                          ("AdaptiveRandomForest", clf.AdaptiveRandomForestClassifier),
                          ("HoeffdingAdaptiveTree", clf.HoeffdingAdaptiveTree),
                          ("LeveragingBagging", clf.LeveragingBagging), ("StreamingRandomPatches", clf.StreamingRandomPatches)]:
            record(name, cls(schema=schema))
    else:
        raise SystemExit(f"unknown experiment {exp}")


if __name__ == "__main__":
    main()
