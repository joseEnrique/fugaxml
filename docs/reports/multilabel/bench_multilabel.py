"""Binary relevance and classifier chains on public multi-label datasets
(docs/reports/2026-12-11-multilabel.md):

    python docs/reports/multilabel/bench_multilabel.py DATA_DIR [river]

DATA_DIR holds the files of the MEKA collection
(https://sourceforge.net/projects/meka/files/Datasets/): Yeast.arff,
Scene.arff, Music.arff, A-TMC7-REDU-X2-500.arff and 20NG-F.arff. Instances
are taken in file order, test-then-train, at most 10,000 per dataset.

With `river` as second argument it runs river's ClassifierChain on the
three small datasets instead (needs `pip install river`), scored with the
same evaluator, and writes results_river.json.
"""
import json
import os
import sys
import time

import numpy as np

from fugaxml.classifier import AdaptiveRandomForestClassifier, HoeffdingTree, NaiveBayes
from fugaxml.evaluation import MultiLabelEvaluator, prequential_evaluation
from fugaxml.multilabel import BinaryRelevance, ClassifierChain, EnsembleOfChains, multilabel_stream_from_file

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1]
LIMIT = 10_000
DATASETS = {"Yeast": ("Yeast.arff", 14), "Scene": ("Scene.arff", 6), "Music": ("Music.arff", 6),
            "TMC2007-500": ("A-TMC7-REDU-X2-500.arff", 22), "20NG": ("20NG-F.arff", 20)}


class NoLabels:
    def __init__(self, schema):
        self.n = schema.get_num_labels()

    def predict(self, instance):
        return np.zeros(self.n, dtype=np.int64)

    def train(self, instance):
        pass


def forest(schema):
    return AdaptiveRandomForestClassifier(schema, ensemble_size=10, random_seed=1)


LEARNERS = {
    "no labels": NoLabels,
    "binary relevance, Naive Bayes": lambda s: BinaryRelevance(s, NaiveBayes),
    "binary relevance, Hoeffding tree": lambda s: BinaryRelevance(s, HoeffdingTree),
    "classifier chain, Naive Bayes": lambda s: ClassifierChain(s, NaiveBayes),
    "classifier chain, Hoeffding tree": lambda s: ClassifierChain(s, HoeffdingTree),
    "binary relevance, random forest of 10": lambda s: BinaryRelevance(s, forest),
    "classifier chain, random forest of 10": lambda s: ClassifierChain(s, forest),
    "ensemble of 10 chains, Naive Bayes": lambda s: EnsembleOfChains(s, NaiveBayes, n_chains=10, seed=1),
    "ensemble of 10 chains, Hoeffding tree": lambda s: EnsembleOfChains(s, HoeffdingTree, n_chains=10, seed=1),
}


def with_river(stream):
    from river import multioutput, naive_bayes, tree

    schema = stream.get_schema()
    names, labels = schema.feature_names, schema.label_names
    out = {}
    for name, base in {"river ClassifierChain, Hoeffding tree": tree.HoeffdingTreeClassifier, "river ClassifierChain, Naive Bayes": naive_bayes.GaussianNB}.items():
        stream.restart()
        model, evaluator, start = multioutput.ClassifierChain(base(), order=list(labels)), MultiLabelEvaluator(schema=schema), time.perf_counter()
        for instance in stream:
            x = dict(zip(names, instance.x.tolist()))
            predicted = model.predict_one(x)
            evaluator.update(instance.y_labels, np.array([int(bool(predicted.get(label, 0))) for label in labels]))
            model.learn_one(x, {label: bool(v) for label, v in zip(labels, instance.y_labels)})
        out[name] = {**evaluator.metrics_dict(), "seconds": time.perf_counter() - start}
    return out


if __name__ == "__main__":
    river = len(sys.argv) > 2 and sys.argv[2] == "river"
    path = os.path.join(HERE, "results_river.json" if river else "results_multilabel.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    for dataset, (file, n_labels) in DATASETS.items():
        if river and dataset not in ("Yeast", "Scene", "Music"):
            continue
        full = multilabel_stream_from_file(os.path.join(DATA, file), labels=-n_labels)
        X, Y = full._X[:LIMIT], full._y[:LIMIT]
        from fugaxml.stream import MultiLabelNumpyStream
        stream = MultiLabelNumpyStream(X, Y, dataset, full.get_schema().feature_names, full.get_schema().label_names)
        entry = results.setdefault(dataset, {"instances": len(X), "features": X.shape[1], "labels": n_labels,
                                             "labels_per_instance": float(Y.sum(axis=1).mean()), "runs": {}})
        if river:
            entry["runs"].update(with_river(stream))
        for name, build in ({} if river else LEARNERS).items():
            if name in entry["runs"]:
                continue
            stream.restart()
            start = time.perf_counter()
            r = prequential_evaluation(stream, build(stream.get_schema()))
            entry["runs"][name] = {**r.cumulative.metrics_dict(), "seconds": time.perf_counter() - start}
            print(dataset, name, {k: round(v, 2) for k, v in entry["runs"][name].items()}, flush=True)
            json.dump(results, open(path, "w"), indent=1)
        json.dump(results, open(path, "w"), indent=1)
        if river:
            for name, v in entry["runs"].items():
                print(dataset, name, {k: round(x, 2) for k, x in v.items()}, flush=True)
