"""Time and predictions of the multi-label learners (docs/reports/2026-12-11-rust-core.md):

    python docs/reports/core/bench_multilabel_core.py DATA_DIR OUT.json PREDICTIONS.npz

DATA_DIR holds the MEKA files of docs/reports/multilabel/bench_multilabel.py.
Every prediction of every run is written to PREDICTIONS.npz, so that two
versions of the library can be compared decision by decision. Seconds are
the best of three runs of the whole test-then-train loop, one thread.
"""
import json
import os
import sys
import time

import numpy as np

from fugaxml.classifier import HoeffdingTree, NaiveBayes
from fugaxml.evaluation import prequential_evaluation
from fugaxml.multilabel import BinaryRelevance, ClassifierChain, EnsembleOfChains, multilabel_stream_from_file

DATA, OUT, PREDICTIONS = sys.argv[1:4]
DATASETS = {"Yeast": ("Yeast.arff", 14), "Scene": ("Scene.arff", 6), "Music": ("Music.arff", 6), "TMC2007-500": ("A-TMC7-REDU-X2-500.arff", 22)}
LEARNERS = {"binary relevance": lambda s, base: BinaryRelevance(s, base), "classifier chain": lambda s, base: ClassifierChain(s, base, seed=1),
            "ensemble of 10 chains": lambda s, base: EnsembleOfChains(s, base, 10)}

if __name__ == "__main__":
    results, predictions = {}, {}
    for dataset, (file, n_labels) in DATASETS.items():
        stream = multilabel_stream_from_file(os.path.join(DATA, file), labels=-n_labels)
        for base in (NaiveBayes, HoeffdingTree):
            for name, build in LEARNERS.items():
                seconds = []
                for _ in range(3):
                    stream.restart()
                    start = time.perf_counter()
                    r = prequential_evaluation(stream, build(stream.get_schema(), base), store_predictions=True)
                    seconds.append(time.perf_counter() - start)
                key = f"{dataset} | {name} | {base.__name__}"
                results[key] = {**r.cumulative.metrics_dict(), "seconds": min(seconds)}
                predictions[key] = r.predictions()
                print(key, {k: round(v, 3) for k, v in results[key].items()}, flush=True)
    json.dump(results, open(OUT, "w"), indent=1)
    np.savez_compressed(PREDICTIONS, **predictions)
