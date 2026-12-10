"""Several variables per window in the classification learners
(docs/reports/2026-12-11-foundation-variates.md):

    python docs/reports/foundation/bench_variates.py DEVICE PTBXL_CACHE OUT.json [model ...]

Part "ptbxl": the 3,000 ECG records of the multi-label report, with lead II
alone, three leads (I, II, V2) and all twelve; five diagnostic groups as a
0/1 vector. Part "uea": two multivariate datasets of the UEA archive
(timeseriesclassification.com, downloaded next to this file), 5,000
shuffled series at most, with their first variable alone and with all.
Variables are encoded each on its own, or jointly (Chronos-2 and
Chronos-3). Linear head and LoRA rank 8, seeds 1 and 2, test-then-train.
"""
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "multilabel"))
import bench_adapt  # noqa: E402
import bench_ptbxl  # noqa: E402  (reads DEVICE, CACHE and OUT from the same arguments)

from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402
from fugaxml.stream import MultiLabelNumpyStream, NumpyStream  # noqa: E402

DEVICE, OUT = sys.argv[1], sys.argv[3]
MODELS = sys.argv[4:] or ["amazon/chronos-bolt-tiny", "autogluon/chronos-2-small", "amazon/chronos-3-tiny"]
LEADS = {"lead II": [1], "leads I, II and V2": [0, 1, 7], "all 12 leads": list(range(12))}
UEA = ["LSST", "WalkingSittingStanding"]
N = 5000


def ptbxl():
    """(records, 12 leads, 1,000 values) in millivolts, and the labels of bench_ptbxl."""
    _, Y = bench_ptbxl.load()
    import csv

    rows = list(csv.DictReader(open(bench_ptbxl.fetch("ptbxl_database.csv"))))[:bench_ptbxl.N]
    X = np.empty((len(rows), 12, 1000))
    for i, row in enumerate(rows):
        header = open(bench_ptbxl.fetch(row["filename_lr"] + ".hea")).read().splitlines()
        gains = np.array([float(line.split()[2].split("(")[0].split("/")[0]) for line in header[1:13]])
        X[i] = (np.fromfile(bench_ptbxl.fetch(row["filename_lr"] + ".dat"), dtype="<i2").reshape(1000, 12) / gains).T
    assert [line.split()[-1] for line in header[1:13]][:2] + [header[8].split()[-1]] == ["I", "II", "V2"], header[1:13]
    return X, Y


def uea(name):
    """(series, variables, length) and labels 0..k-1, training and test parts together."""
    folder = os.path.join(HERE, ".scratch", "uea")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".zip")
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip", path)
    X, y = [], []
    with zipfile.ZipFile(path) as z:
        for part in ("TRAIN", "TEST"):
            data = False
            for line in io.TextIOWrapper(z.open(f"{name}_{part}.ts"), encoding="utf-8"):
                line = line.strip()
                if data and line:
                    *variables, label = line.split(":")
                    X.append([np.array(v.split(","), dtype=float) for v in variables])
                    y.append(label)
                data = data or line.lower() == "@data"
    X = np.array(X)
    assert X.ndim == 3 and np.isfinite(X).all(), (name, X.shape)
    return X, np.unique(y, return_inverse=True)[1]


def learner(schema, model_id, variates, joint, adapter, seed):
    model = FoundationModel.from_pretrained(model_id, backend="torch", device=DEVICE)
    # Chronos-2 small with 12 leads of 1,000 values and steps of 32 new and 32 replayed instances does not fit in 8 GB.
    small = {"update_every": 8} if variates >= 12 and "chronos-2" in model_id else {}
    return OnlineAdapterLearner(schema, model, adapter=adapter, seed=seed, variates=variates, joint=joint, **small)


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__}
    todo = []  # (key, function)
    X12, Y = ptbxl()
    for leads, index in LEADS.items():
        X = np.ascontiguousarray(X12[:, index].reshape(len(X12), -1))
        for model_id in MODELS:
            for joint in ([False, True] if len(index) > 1 and "bolt" not in model_id else [False]):
                for name, adapter in (("linear head", None), ("LoRA rank 8", LoRA(rank=8, alpha=16))):
                    for seed in (1, 2):
                        key = f"ptbxl | {leads} | {model_id} | {'joint' if joint else 'each on its own'} | {name} | {seed}"

                        def run(X=X, model_id=model_id, joint=joint, adapter=adapter, seed=seed, n=len(index)):
                            stream = MultiLabelNumpyStream(X, Y)
                            r = bench_ptbxl.score(stream, learner(stream.get_schema(), model_id, n, joint, adapter, seed))
                            return {k: r[k] for k in ("macro_f1", "micro_f1", "hamming_loss", "exact_match", "macro_f1_last_1000", "seconds")}

                        todo.append((key, run))
    for dataset in UEA:
        X3, y_all = uea(dataset)
        results[f"{dataset} shape"] = [int(v) for v in X3.shape] + [int(y_all.max() + 1)]
        for seed in (1, 2):
            order = np.random.default_rng(seed).permutation(len(y_all))[:N]
            y = y_all[order].astype(np.int64)
            for variables, index in (("first variable", [0]), ("all variables", list(range(X3.shape[1])))):
                X = np.ascontiguousarray(X3[order][:, index].reshape(len(order), -1))
                for model_id in MODELS:
                    for joint in ([False, True] if len(index) > 1 and "bolt" not in model_id else [False]):
                        for name, adapter in (("linear head", None), ("LoRA rank 8", LoRA(rank=8, alpha=16))):
                            key = f"{dataset} | {variables} | {model_id} | {'joint' if joint else 'each on its own'} | {name} | {seed}"

                            def run(X=X, y=y, model_id=model_id, joint=joint, adapter=adapter, seed=seed, n=len(index)):
                                start = time.perf_counter()
                                hits = bench_adapt.prequential(learner(NumpyStream(X, y).get_schema(), model_id, n, joint, adapter, seed), X, y)[0]
                                return {"accuracy": 100 * float(hits.mean()), "last_1000": 100 * float(hits[-1000:].mean()), "seconds": time.perf_counter() - start}

                            todo.append((key, run))
    for key, run in todo:
        if key not in results:
            try:
                results[key] = run()
            except torch.OutOfMemoryError:  # recorded, not worked around: the cell is reported as not fitting in 8 GB
                results[key] = {"out_of_memory": 1.0}
                torch.cuda.empty_cache()
            print(key, {k: round(v, 1) for k, v in results[key].items()}, flush=True)
            json.dump(results, open(OUT, "w"), indent=1)
