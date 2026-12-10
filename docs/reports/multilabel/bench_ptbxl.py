"""Multi-label foundation learners on PTB-XL, a public set of ECGs with
several diagnoses per record (docs/reports/2026-12-11-multilabel.md):

    python docs/reports/multilabel/bench_ptbxl.py DEVICE CACHE_DIR OUT.json

Downloads from PhysioNet (PTB-XL 1.0.3, CC BY 4.0) the metadata and the 100 Hz
signals of the first N records into CACHE_DIR. Stream: the records in the
order of their identifier, lead II (1,000 values, 10 seconds), target: the
five diagnostic superclasses (NORM, MI, STTC, CD, HYP) as a 0/1 vector.
Test-then-train, instance by instance.
"""
import ast
import csv
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fugaxml.classifier import AdaptiveRandomForestClassifier
from fugaxml.evaluation import prequential_evaluation
from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner
from fugaxml.multilabel import BinaryRelevance
from fugaxml.stream import MultiLabelNumpyStream

DEVICE, CACHE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = "https://physionet.org/files/ptb-xl/1.0.3/"
N, LEAD, CLASSES = 3000, 1, ["NORM", "MI", "STTC", "CD", "HYP"]


def fetch(name):
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        request = urllib.request.Request(BASE + name, headers={"User-Agent": "python-urllib"})
        for attempt in range(6):  # PhysioNet drops a connection now and then
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))
        part = f"{path}.{os.getpid()}.part"
        with open(part, "wb") as f:
            f.write(data)
        os.replace(part, path)
    return path


def load():
    superclass = {row[""]: row["diagnostic_class"] for row in csv.DictReader(open(fetch("scp_statements.csv"))) if row["diagnostic"] == "1.0"}
    rows = list(csv.DictReader(open(fetch("ptbxl_database.csv"))))[:N]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, [row["filename_lr"] + ext for row in rows for ext in (".hea", ".dat")]))
    X, Y = np.empty((len(rows), 1000)), np.zeros((len(rows), len(CLASSES)), dtype=int)
    for i, row in enumerate(rows):
        header = open(fetch(row["filename_lr"] + ".hea")).read().splitlines()
        assert header[0].split()[1:4] == ["12", "100", "1000"], header[0]
        fields = header[1 + LEAD].split()
        assert fields[1] == "16" and fields[-1] == "II", fields  # 16-bit samples, lead II
        gain = float(fields[2].split("(")[0].split("/")[0])
        X[i] = np.fromfile(fetch(row["filename_lr"] + ".dat"), dtype="<i2").reshape(1000, 12)[:, LEAD] / gain  # millivolts
        for code in ast.literal_eval(row["scp_codes"]):
            if code in superclass:
                Y[i, CLASSES.index(superclass[code])] = 1
    return X, Y


class NoLabels:
    def __init__(self, schema):
        self.n = schema.get_num_labels()

    def predict(self, instance):
        return np.zeros(self.n, dtype=np.int64)

    def train(self, instance):
        pass


def score(stream, learner, start=None):
    start = start or time.perf_counter()
    r = prequential_evaluation(stream, learner, store_predictions=True, store_y=True)
    last = r.predictions()[-1000:], r.ground_truth_y()[-1000:]
    tp, fp, fn = (last[0] & last[1]).sum(0), (last[0] & ~last[1] & 1).sum(0), (~last[0] & 1 & last[1]).sum(0)
    return {**r.cumulative.metrics_dict(), "per_label_f1": r.cumulative.per_label_f1().tolist(),
            "macro_f1_last_1000": float(np.mean(100 * 2 * tp / np.maximum(2 * tp + fp + fn, 1))), "seconds": time.perf_counter() - start}


def forest(schema):
    return BinaryRelevance(schema, lambda s: AdaptiveRandomForestClassifier(s, ensemble_size=10, random_seed=1))


if __name__ == "__main__":
    import torch

    X, Y = load()
    results = json.load(open(OUT)) if os.path.exists(OUT) else {
        "device": DEVICE, "torch": torch.__version__, "instances": len(X), "labels": CLASSES,
        "share_with_each_label": Y.mean(axis=0).tolist(), "labels_per_instance": float(Y.sum(axis=1).mean()), "runs": {}}
    runs = {"no labels": lambda: score(MultiLabelNumpyStream(X, Y), NoLabels(MultiLabelNumpyStream(X, Y).get_schema())),
            "raw signal, binary relevance, random forest of 10": lambda: score(MultiLabelNumpyStream(X, Y), forest(MultiLabelNumpyStream(X, Y).get_schema()))}
    for model_id in ("amazon/chronos-t5-tiny", "amazon/chronos-bolt-tiny", "amazon/chronos-3-tiny"):
        short = model_id.split("/")[1]

        def frozen(model_id=model_id):
            start = time.perf_counter()
            model = FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE)
            E = np.concatenate([model.embed(X[i:i + 64]) for i in range(0, len(X), 64)])  # embeddings need no labels
            stream = MultiLabelNumpyStream(E, Y)
            return score(stream, forest(stream.get_schema()), start)

        runs[f"{short}, frozen embeddings, binary relevance, random forest of 10"] = frozen
        for seed in (1, 2, 3):
            for name, adapter in (("linear head", None), ("LoRA rank 8", LoRA(rank=8, alpha=16))):
                def adapted(model_id=model_id, adapter=adapter, seed=seed):
                    stream = MultiLabelNumpyStream(X, Y)
                    model = FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE)
                    return score(stream, OnlineAdapterLearner(stream.get_schema(), model, adapter=adapter, seed=seed))

                runs[f"{short}, {name} | seed {seed}"] = adapted
    for name, run in runs.items():
        if name not in results["runs"]:
            results["runs"][name] = run()
            print(name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in results["runs"][name].items() if k != "per_label_f1"}, flush=True)
            json.dump(results, open(OUT, "w"), indent=1)
