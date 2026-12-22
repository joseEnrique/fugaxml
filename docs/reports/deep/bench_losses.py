"""Binary cross-entropy, focal and adaptive focal loss on the per-machine LSTM of python/examples/lstm_per_machine.py.

    python bench_losses.py losses   # 3 losses x 5 seeds, appended to results.jsonl
    python bench_losses.py cost     # time per reading and cost of a checkpoint

Every loss gets the same readings in the same order, the same first weights (the seed fixes both), the same
optimiser, micro-batch, replay buffer and number of steps. One PyTorch thread per run.
"""
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python", "examples"))
N, MACHINES, WARM_UP = 40000, 4, 4000


def losses():
    from fugaxml.deep import AdaptiveFocalLoss, FocalLoss

    return {"bce": None, "focal": FocalLoss, "adaptive_focal": AdaptiveFocalLoss}


def one(job):
    import torch

    torch.set_num_threads(1)
    import lstm_per_machine as example
    from fugaxml.evaluation import MultiLabelEvaluator, ProbabilisticEvaluator

    name, seed = job
    start = time.perf_counter()
    truth, given, learners = example.run(losses()[name], MACHINES, N, seed)
    seconds = time.perf_counter() - start
    truth, given = truth[WARM_UP:], given[WARM_UP:]
    counts = MultiLabelEvaluator()
    ranking = [ProbabilisticEvaluator() for _ in example.LABELS]
    for y, p in zip(truth, given):
        counts.update(y, (p >= 0.5).astype(int))
        for label, evaluator in enumerate(ranking):
            evaluator.update(int(y[label]), float(p[label]))
    row = {"loss": name, "seed": seed, "readings": N, "scored": len(truth), "seconds": round(seconds, 1),
           "steps": sum(l.telemetry["updates"] for l in learners.values()),
           "positives": truth.mean(axis=0).round(4).tolist(), "macro_f1": counts.macro_f1(), "hamming_loss": counts.hamming_loss(),
           "f1": np.nan_to_num(counts.per_label_f1()).round(2).tolist(),
           "pr_auc": [round(e.metrics_dict()["pr_auc"], 4) for e in ranking],
           "predicted_positive": (given >= 0.5).mean(axis=0).round(4).tolist()}
    return row


def cost():
    import torch

    torch.set_num_threads(1)
    import lstm_per_machine as example
    from fugaxml.deep import TorchLearner

    start = time.perf_counter()
    _, _, learners = example.run(None, MACHINES, 8000, 0)
    per_reading = 1e6 * (time.perf_counter() - start) / 8000
    learner = learners[0]
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "learner.pt")
        start = time.perf_counter()
        for _ in range(20):
            learner.save_checkpoint(path)
        save = 1e3 * (time.perf_counter() - start) / 20
        start = time.perf_counter()
        for _ in range(20):
            TorchLearner.from_checkpoint(path)
        load = 1e3 * (time.perf_counter() - start) / 20
        size = os.path.getsize(path)
    print(json.dumps({"microseconds_per_reading": round(per_reading, 1), "step_seconds_share": round(
        sum(l.telemetry["update_seconds"] for l in learners.values()) / (per_reading * 8000 / 1e6), 3),
        "checkpoint_save_ms": round(save, 2), "checkpoint_load_ms": round(load, 2), "checkpoint_bytes": size,
        "replayed": len(learner.replay), "parameters": sum(p.numel() for p in learner.module.parameters())}))


if __name__ == "__main__":
    if sys.argv[1] == "cost":
        cost()
    else:
        jobs = [(name, seed) for seed in range(5) for name in ("bce", "focal", "adaptive_focal")]
        with Pool(5) as pool, open(os.path.join(HERE, "results.jsonl"), "a") as out:
            for row in pool.imap(one, jobs):
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(row["loss"], row["seed"], round(row["macro_f1"], 1), row["f1"], row["pr_auc"], flush=True)
