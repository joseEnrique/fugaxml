"""Selection metric in fugaxml's AutoML: does ranking candidates by kappa
or macro F1 instead of accuracy change the result? 75 HoeffdingTree configs
(CapyMOA notebook grid), SuccessiveHalving and Bandit, on Electricity and
Covertype (imbalanced, 7 classes). Run from the repository root with the
project's venv. Writes results.csv next to this file."""
import csv, itertools, os
import numpy as np
from fugaxml.stream import stream_from_file
import fugaxml.classifier as rc
import fugaxml.automl as ra
from fugaxml.evaluation import prequential_evaluation

HERE = os.path.dirname(os.path.abspath(__file__))
grid = list(itertools.product([50, 100, 200, 300, 400], [0.001, 0.01, 0.05, 0.1, 0.2], [0.05, 0.1, 0.2]))
rows = []
for data, n in (("electricity", 20000), ("covtype", 20000)):
    st = stream_from_file(f"benchmarks/data/real/{data}.arff")
    schema = st.get_schema()
    def pool():
        return [rc.HoeffdingTree(schema, grace_period=g, confidence=c, tie_threshold=t) for g, c, t in grid]
    for metric in ("accuracy", "kappa", "kappa_m", "f1_score"):
        for method in ("SuccessiveHalving", "Bandit"):
            for seed in ((1,) if method == "SuccessiveHalving" else (1, 2, 3, 4, 5)):
                if method == "SuccessiveHalving":
                    m = ra.SuccessiveHalvingClassifier(schema, base_classifiers=pool(), budget=40000, eta=2.0, min_models=1, evaluation_metric=metric)
                else:
                    m = ra.BanditClassifier(schema, random_seed=seed, base_classifiers=pool(), metric=metric, policy=ra.EpsilonGreedy(epsilon=0.1, burn_in=150))
                r = prequential_evaluation(st, m, max_instances=n, window_size=None)
                c = r.cumulative
                rows.append(dict(data=data, method=method, metric=metric, seed=seed, accuracy=c.accuracy(), kappa=c.kappa(),
                                 kappa_m=c.kappa_m(), macro_f1=c.metrics_dict()["F1 Score macro (percent)"], seconds=r.wallclock()))
                print(rows[-1], flush=True)
with open(os.path.join(HERE, "results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
