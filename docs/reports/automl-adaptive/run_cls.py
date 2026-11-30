"""Classification experiments of automl2: AdaptiveModelSelectionClassifier
(AMS) against CapyMOA's SuccessiveHalving / Bandit / AutoClass, our ports of
them, and every single candidate. Appends one row per run to raw/<exp>.csv
(metric = accuracy, %).

    python run_cls.py <exp> --lib <capymoa|fugaxml> [--only m1,m2] [--jobs J] [--runs N]

Experiments (stream, rows, evaluation window, pool):
  elec20k_ht75     Electricity, 20000, 2500, the notebook's 75 HoeffdingTree configurations
  elec8k_mixed14   Electricity,  8000, 2000, the notebook's 14 mixed models
  sea_mixed14      sea_drift.arff,  8000, 500, the 14 mixed models
  agrawal_mixed14  agrawal_drift.arff, 40000, 4000, the 14 mixed models
  rbf_mixed14      rbf_abrupt.arff, 15000, 1500, the 14 mixed models (abrupt drift)
  sine_mixed14     sine_gradual.arff, 15000, 1500, the 14 mixed models (gradual drift)

Seeds: mixed14 pools contain randomised ensembles (ARF, LB, SRP); methods
suffixed `_bs` build the candidates with random_seed 1..N (both libraries),
the others use each library's default seeds. Bandit / AutoClass use
random_seed 1..N / 0..N-1 in fugaxml; CapyMOA ignores their seed
(repeated runs).
"""
from __future__ import annotations

import argparse
import json
import tempfile

from common import DATA, ELEC, ENHANCED, RAW, SETTINGS, append, lib_modules, log

EXPS = {
    "elec20k_ht75": (ELEC, 20000, 2500, "ht75"),
    "elec8k_mixed14": (ELEC, 8000, 2000, "mixed14"),
    "sea_mixed14": (str(DATA / "sea_drift.arff"), 8000, 500, "mixed14"),
    "agrawal_mixed14": (str(DATA / "agrawal_drift.arff"), 40000, 4000, "mixed14"),
    "rbf_mixed14": (str(DATA / "rbf_abrupt.arff"), 15000, 1500, "mixed14"),
    "sine_mixed14": (str(DATA / "sine_gradual.arff"), 15000, 1500, "mixed14"),
}

#: AMS variants: name -> constructor keyword arguments.
AMS_VARIANTS = {
    "AMS": {},
    "AMS_reset2": {"reset_worst": 2},
    "AMS_nodrift": {"drift_delta": None},
    "AMS_w1000_m1": {"window_size": 1000, "top_m": 1},
    "AMS_w500_m3": {"window_size": 500, "top_m": 3},
}


def ht_grid(clf, schema):
    return [
        clf.HoeffdingTree(schema=schema, grace_period=g, confidence=c, tie_threshold=t)
        for g in [50, 100, 200, 300, 400]
        for c in [0.001, 0.01, 0.05, 0.1, 0.2]
        for t in [0.05, 0.1, 0.2]
    ]


def ht_names():
    return [f"HT(g={g},c={c},t={t})" for g in [50, 100, 200, 300, 400] for c in [0.001, 0.01, 0.05, 0.1, 0.2]
            for t in [0.05, 0.1, 0.2]]


MIXED_NAMES = ["HT(g=100,c=0.001)", "HT(g=100,c=0.01)", "HT(g=200,c=0.001)", "HT(g=200,c=0.01)", "KNN(k=3)",
               "KNN(k=5)", "ARF(60)", "ARF(80)", "HAT(g=100)", "HAT(g=200)", "LB(60)", "LB(80)", "SRP(60)", "SRP(80)"]
RANDOMISED = {"ARF(60)", "ARF(80)", "LB(60)", "LB(80)", "SRP(60)", "SRP(80)"}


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
    tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(cfg, tf)
    tf.close()
    return tf.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=sorted(EXPS))
    ap.add_argument("--lib", required=True, choices=["capymoa", "fugaxml"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1, help="fugaxml: number_of_jobs / numberOfCores")
    ap.add_argument("--only", default="", help="comma-separated method names (prefix match with '*')")
    ap.add_argument("--tag", default="", help="suffix of the output file (raw/<exp><tag>.csv)")
    ap.add_argument("--first-run", type=int, default=0, help="AutoClass: first run index (resume)")
    a = ap.parse_args()
    lib, exp = a.lib, a.exp
    ours = lib == "fugaxml"
    clf, automl, sff, preq = lib_modules(lib)
    path, n, w, pool = EXPS[exp]
    out = RAW / f"{exp}{a.tag}.csv"
    stream = sff(path)
    schema = stream.get_schema()
    sname = path.split("/")[-1].removesuffix(".arff")
    only = [s for s in a.only.split(",") if s]
    jobs_kw = {"number_of_jobs": a.jobs} if ours else {}

    def wanted(method):
        if not only:
            return True
        return any(method == o or (o.endswith("*") and method.startswith(o[:-1])) for o in only)

    def record(method, make, seed="", note=""):
        if not wanted(method):
            return
        learner = make()
        r = preq(stream, learner, max_instances=n, window_size=w)
        acc = r.cumulative.accuracy() if ours else r["cumulative"].accuracy()
        wall, cpu = float(r["wallclock"]), float(r["cpu_time"])
        log(f"{exp} {lib} {method} seed={seed} acc={acc:.3f} wall={wall:.3f}s {note}")
        append(out, [dict(experiment=exp, stream=sname, method=method, library=lib, seed=seed, instances=n,
                          metric="accuracy", value=f"{acc:.4f}", wall_s=f"{wall:.4f}", cpu_s=f"{cpu:.4f}",
                          n_jobs=a.jobs if ours else 1, note=note)])

    runs = range(1, a.runs + 1)
    if pool == "ht75":
        cands = lambda seed=None: ht_grid(clf, schema)  # noqa: E731  (deterministic)
        names = ht_names()
        budget = 2 * n
        sh_min, eps = 1, 0.1
        ac_cfg, ac_bases = SETTINGS, [clf.HoeffdingTree]
    else:
        cands = lambda seed=None: mixed14(clf, schema, seed)  # noqa: E731
        names = MIXED_NAMES
        budget = n if exp == "elec8k_mixed14" else 3 * n
        sh_min, eps = 2, 0.3
        ac_cfg = ENHANCED
        ac_bases = [clf.KNN, clf.HoeffdingTree, clf.HoeffdingAdaptiveTree, clf.AdaptiveRandomForestClassifier,
                    clf.LeveragingBagging, clf.StreamingRandomPatches]

    # --- CapyMOA's three methods (and our ports) ---------------------------
    for s in range(a.first_run, a.runs):
        def autoclass(s=s):
            if ours:
                cfg = config_copy(ac_cfg, numberOfCores=a.jobs) if a.jobs != 1 else ac_cfg
                return automl.AutoClass(schema=schema, random_seed=s, configuration_json=cfg, base_classifiers=ac_bases)
            return automl.AutoClass(schema=schema, configuration_json=ac_cfg, base_classifiers=ac_bases)
        record("AutoClass", autoclass, s if ours else f"run{s}", "" if ours else "seed ignored by MOA")
    record("SuccessiveHalving", lambda: automl.SuccessiveHalvingClassifier(
        schema=schema, base_classifiers=cands(), budget=budget, eta=2.0, min_models=sh_min, **jobs_kw))
    for s in runs:
        kw = {"random_seed": s} if ours else {}
        record("Bandit", lambda s=s, kw=kw: automl.BanditClassifier(
            schema=schema, base_classifiers=cands(), policy=automl.EpsilonGreedy(epsilon=eps, burn_in=150), **kw),
            s if ours else f"run{s}", "" if ours else "seed ignored (global random)")
    if pool == "mixed14":
        for s in runs:
            record("SuccessiveHalving_bs", lambda s=s: automl.SuccessiveHalvingClassifier(
                schema=schema, base_classifiers=cands(s), budget=budget, eta=2.0, min_models=sh_min, **jobs_kw),
                s, "random_seed of the ARF/LB/SRP candidates")

    # --- AMS (fugaxml only) --------------------------------------------
    if ours:
        for name, kw in AMS_VARIANTS.items():
            if pool == "ht75":
                record(name, lambda kw=kw: automl.AdaptiveModelSelectionClassifier(
                    schema=schema, base_classifiers=cands(), **kw, **jobs_kw), "", "deterministic")
            else:
                record(name, lambda kw=kw: automl.AdaptiveModelSelectionClassifier(
                    schema=schema, base_classifiers=cands(), **kw, **jobs_kw), "", "default candidate seeds")
                for s in runs:
                    record(name + "_bs", lambda s=s, kw=kw: automl.AdaptiveModelSelectionClassifier(
                        schema=schema, base_classifiers=cands(s), **kw, **jobs_kw), s,
                        "random_seed of the ARF/LB/SRP candidates")

    # --- every single candidate ---------------------------------------------
    for i, nm in enumerate(names):
        record(f"single:{nm}", lambda i=i: cands()[i], "", "default seed")
        if pool == "mixed14" and nm in RANDOMISED:
            for s in runs:
                record(f"single_bs:{nm}", lambda i=i, s=s: cands(s)[i], s, "random_seed of the candidate")


if __name__ == "__main__":
    main()
