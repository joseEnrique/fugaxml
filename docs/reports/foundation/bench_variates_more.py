"""Variables of different lengths in one window, and adapters in the layers
that mix the variables (docs/reports/2026-12-11-foundation-variates.md,
"Different lengths" and "Adapters in the mixing layers"):

    python docs/reports/foundation/bench_variates_more.py DEVICE PTBXL_CACHE OUT.json [model ...]

Data as in bench_variates.py: PTB-XL with leads I, II and V2 (and all
twelve for the mixing layers), LSST and WalkingSittingStanding with all
their variables. LoRA rank 8, seeds 1 and 2, test-then-train.

- "lengths": every variable at its rate; the variables at odd positions at
  a quarter of the rate (each value the mean of four; the others whole);
  and all at a quarter. Each on its own, and jointly for Chronos-2 and
  Chronos-3. No dataset here is sampled at several rates at its source.
- "joint, last value repeated": the same variables at a quarter, brought
  back to the length of the others before the learner by repeating each
  value four times (the oldest steps take the first value where the length
  is not a multiple of four), then `variates=n, joint=True`.
- "mixing": joint encoding with `LoRA(mixing_layers=False)` and `True`.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_variates as base  # noqa: E402  (DEVICE, OUT and MODELS from the same arguments; it adds the folder of bench_ptbxl to the path)
import bench_adapt  # noqa: E402, I001
import bench_ptbxl  # noqa: E402

from fugaxml.foundation import FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402
from fugaxml.stream import MultiLabelNumpyStream, NumpyStream  # noqa: E402

FACTOR = 4


def quarter(X):
    """(series, variables, length) at a quarter of the rate: means of four values, the oldest ones dropped if they do not fill a block."""
    length = X.shape[2] // FACTOR * FACTOR
    return X[:, :, -length:].reshape(X.shape[0], X.shape[1], -1, FACTOR).mean(axis=3)


def rates(X):
    """name -> (flat instances, lengths of the variables)."""
    low = quarter(X)
    mixed = [low[:, k] if k % 2 else X[:, k] for k in range(X.shape[1])]
    return {"every variable whole": (X.reshape(len(X), -1), [X.shape[2]] * X.shape[1]),
            "odd variables at a quarter": (np.hstack(mixed), [v.shape[1] for v in mixed]),
            "every variable at a quarter": (low.reshape(len(X), -1), [low.shape[2]] * X.shape[1])}


def repeated(X):
    """(series, variables, length): the odd variables as in `rates`, each value repeated over the steps it averages."""
    low = np.repeat(quarter(X), FACTOR, axis=2)
    low = np.concatenate([np.repeat(low[:, :, :1], X.shape[2] - low.shape[2], axis=2), low], axis=2)
    out = X.copy()
    out[:, 1::2] = low[:, 1::2]
    return out.reshape(len(X), -1)


def learner(schema, model_id, lengths, joint, mixing, seed):
    model = FoundationModel.from_pretrained(model_id, backend="torch", device=base.DEVICE)
    small = {"update_every": 8} if len(lengths) >= 12 and "chronos-2" in model_id else {}  # as bench_variates
    variates = len(lengths) if len(set(lengths)) == 1 else lengths
    return OnlineAdapterLearner(schema, model, adapter=LoRA(rank=8, alpha=16, mixing_layers=mixing), seed=seed, variates=variates, joint=joint, **small)


def score(X, y, multilabel, build):
    if multilabel:
        stream = MultiLabelNumpyStream(X, y)
        r = bench_ptbxl.score(stream, build(stream.get_schema()))
        return {k: r[k] for k in ("macro_f1", "micro_f1", "hamming_loss", "exact_match", "seconds")}
    start = time.perf_counter()
    hits = bench_adapt.prequential(build(NumpyStream(X, y).get_schema()), X, y)[0]
    return {"accuracy": 100 * float(hits.mean()), "seconds": time.perf_counter() - start}


if __name__ == "__main__":
    results = json.load(open(base.OUT)) if os.path.exists(base.OUT) else {"device": base.DEVICE, "torch": torch.__version__}
    X12, Y = base.ptbxl()
    data = {"ptbxl, leads I, II and V2": [(1, X12[:, base.LEADS["leads I, II and V2"]], Y, True), (2, X12[:, base.LEADS["leads I, II and V2"]], Y, True)],
            "ptbxl, all 12 leads": [(1, X12, Y, True), (2, X12, Y, True)]}
    for name in base.UEA:
        X3, y_all = base.uea(name)
        orders = {seed: np.random.default_rng(seed).permutation(len(y_all))[:base.N] for seed in (1, 2)}
        data[name] = [(seed, X3[order], y_all[order].astype(np.int64), False) for seed, order in orders.items()]
    todo = []
    for dataset, runs in data.items():
        for seed, X, y, multilabel in runs:
            for model_id in base.MODELS:
                mixes = "bolt" not in model_id
                if dataset != "ptbxl, all 12 leads":
                    for rate, (flat, lengths) in rates(X).items():
                        for joint in ([False, True] if mixes else [False]):
                            key = f"lengths | {dataset} | {rate} | {model_id} | {'joint' if joint else 'each on its own'} | {seed}"
                            todo.append((key, lambda flat=flat, lengths=lengths, joint=joint, y=y, multilabel=multilabel, model_id=model_id, seed=seed:
                                         score(np.ascontiguousarray(flat), y, multilabel, lambda schema: learner(schema, model_id, lengths, joint, False, seed))))
                if mixes and dataset != "ptbxl, all 12 leads":
                    key = f"lengths | {dataset} | odd variables at a quarter | {model_id} | joint, last value repeated | {seed}"
                    todo.append((key, lambda X=X, y=y, multilabel=multilabel, model_id=model_id, seed=seed:
                                 score(repeated(X), y, multilabel, lambda schema: learner(schema, model_id, [X.shape[2]] * X.shape[1], True, False, seed))))
                if mixes:
                    for mixing in (False, True):
                        key = f"mixing | {dataset} | {model_id} | {'adapters in the mixing layers too' if mixing else 'adapters in the series layers'} | {seed}"
                        todo.append((key, lambda X=X, mixing=mixing, y=y, multilabel=multilabel, model_id=model_id, seed=seed:
                                     score(np.ascontiguousarray(X.reshape(len(X), -1)), y, multilabel,
                                           lambda schema: learner(schema, model_id, [X.shape[2]] * X.shape[1], True, mixing, seed))))
    for key, run in todo:
        if key not in results:
            try:
                results[key] = run()
            except torch.OutOfMemoryError:  # recorded, not worked around
                results[key] = {"out_of_memory": 1.0}
                torch.cuda.empty_cache()
            print(key, {k: round(v, 1) for k, v in results[key].items()}, flush=True)
            json.dump(results, open(base.OUT, "w"), indent=1)
