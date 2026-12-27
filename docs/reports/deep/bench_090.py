"""Measurements of the 0.9.0 additions to fugaxml.deep; rows are appended to results_090.jsonl.

    python bench_090.py thresholds   # 3 losses x 5 seeds: decisions at 0.5 and with OnlineThresholds
    python bench_090.py partial      # half of the labels hidden: masked loss, unknown as negative, all labels
    python bench_090.py targets      # regression with and without normalize_targets
    python bench_090.py forgetting   # 5 tasks in sequence, with and without replay: continual_metrics
    python bench_090.py device cpu   # cost of training and of prediction, float32 and mixed precision
    python bench_090.py device cuda  # the same on a GPU (cuda:1 for the second card)

The first two use the per-machine LSTM and the synthetic readings of python/examples/lstm_per_machine.py. Every
variant of a part gets the same data in the same order and the same first weights (the seed fixes both). One
PyTorch thread per run, except in `device`.
"""
import functools
import json
import os
import platform
import sys
import time
from collections import deque
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python", "examples"))
N, MACHINES, WARM_UP, SEEDS = 40000, 4, 4000, 5


def write(row):
    with open(os.path.join(HERE, "results_090.jsonl"), "a") as out:
        out.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


# -- thresholds and partial labels -------------------------------------------------------------------------------
def machines_run(job):
    """One pass over the readings: a learner per machine inside OnlineThresholds. `hide` is the share of labels
    replaced by -1 before training ("mask") or by 0 ("negative"); the metrics are always against every true label."""
    import torch

    torch.set_num_threads(1)
    import lstm_per_machine as example
    from fugaxml.deep import AdaptiveFocalLoss, FocalLoss, TorchLearner
    from fugaxml.evaluation import MultiLabelEvaluator, MultiLabelProbabilisticEvaluator
    from fugaxml.foundation.replay import ReservoirReplay
    from fugaxml.multilabel import OnlineThresholds
    from fugaxml.stream import MultiLabelInstance, MultiLabelSchema

    part, name, hide, how, seed = job
    loss = {"bce": lambda: None, "focal": FocalLoss, "adaptive_focal": AdaptiveFocalLoss}[name]
    schema = MultiLabelSchema([f"{s}_{t}" for t in range(example.STEPS) for s in ("temperature", "vibration", "pressure")], example.LABELS)
    scale, hidden = np.array([1.0, 0.05, 0.1]), np.random.default_rng(1000 + seed)
    learners, history = {}, {}
    fixed, learned, ranking = MultiLabelEvaluator(), MultiLabelEvaluator(), MultiLabelProbabilisticEvaluator()
    positives = {"fixed": np.zeros(3), "learned": np.zeros(3)}
    start = time.perf_counter()
    for i, (m, x, y) in enumerate(example.readings(MACHINES, N, seed)):
        if m not in learners:
            torch.manual_seed(seed * 1000 + m)
            learners[m] = OnlineThresholds(TorchLearner(
                schema, example.Recurrent(), loss=loss(), optimizer=functools.partial(torch.optim.Adam, lr=0.005),
                update_every=16, replay=ReservoirReplay(256, seed), input_shape=(example.STEPS, example.SENSORS)))
            history[m] = deque([x / scale] * example.STEPS, maxlen=example.STEPS)
        history[m].append(x / scale)
        features = np.concatenate(history[m])
        decision, proba = learners[m].predict_with_context(MultiLabelInstance(schema, features, y))
        if i >= WARM_UP:
            fixed.update(y, (proba >= 0.5).astype(int))
            learned.update(y, decision)
            ranking.update(y, proba)
            positives["fixed"] += proba >= 0.5
            positives["learned"] += decision
        given = y.copy()
        if hide:
            given[hidden.random(len(y)) < hide] = -1 if how == "mask" else 0
        learners[m].train(MultiLabelInstance(schema, features, given), context=proba)
    scored = N - WARM_UP
    return {"part": part, "loss": name, "hidden": hide, "unknown_as": how, "seed": seed, "readings": N, "scored": scored,
            "seconds": round(time.perf_counter() - start, 1),
            "macro_f1_fixed": fixed.macro_f1(), "macro_f1_learned": learned.macro_f1(),
            "f1_fixed": np.nan_to_num(fixed.per_label_f1()).round(2).tolist(), "f1_learned": np.nan_to_num(learned.per_label_f1()).round(2).tolist(),
            "hamming_fixed": fixed.hamming_loss(), "hamming_learned": learned.hamming_loss(),
            "predicted_positive_fixed": (positives["fixed"] / scored).round(4).tolist(),
            "predicted_positive_learned": (positives["learned"] / scored).round(4).tolist(),
            **{k: round(v, 4) for k, v in ranking.metrics_dict().items() if k != "instances"},
            "thresholds": np.mean([l.thresholds for l in learners.values()], axis=0).round(3).tolist()}


# -- regression targets ------------------------------------------------------------------------------------------
def targets_run(job):
    import torch

    torch.set_num_threads(1)
    from fugaxml.deep import TorchLearner
    from fugaxml.stream import NumpyStream

    normalise, offset, spread, seed = job
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(20000, 8))
    y = offset + spread * (np.sin(X[:, 0]) + X[:, 1] ** 2 + 0.1 * rng.normal(size=len(X)))
    stream = NumpyStream(X, y, target_type="numeric")
    torch.manual_seed(seed)
    module = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    learner = TorchLearner(stream.get_schema(), module, optimizer=functools.partial(torch.optim.Adam, lr=0.01), normalize_targets=normalise)
    errors = []
    for instance in stream:
        errors.append(abs(learner.predict(instance) - instance.y_value))
        learner.train(instance)
    return {"part": "targets", "normalize_targets": normalise, "offset": offset, "spread": spread, "seed": seed, "instances": len(X),
            "target_deviation": round(float(y.std()), 2), "mae_first_2000": round(float(np.mean(errors[:2000])), 3),
            "mae_last_10000": round(float(np.mean(errors[10000:])), 3)}


# -- forgetting --------------------------------------------------------------------------------------------------
def forgetting_run(job):
    """Five tasks one after another: the same four classes (Gaussian blobs in 20 features) with the features in
    another order in every task. accuracy[i][j]: on 1,000 held-out instances of task j after the stream of task i."""
    import torch

    torch.set_num_threads(1)
    from fugaxml.deep import TorchLearner
    from fugaxml.evaluation import continual_metrics
    from fugaxml.foundation.replay import ReservoirReplay
    from fugaxml.stream import LabeledInstance, NumpyStream

    replay, seed = job
    tasks, per_task, classes, features = 5, 3000, 4, 20
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, 1.5, size=(classes, features))

    def draw(n, order):
        y = rng.integers(classes, size=n)
        return (centres[y] + rng.normal(size=(n, features)))[:, order], y

    orders = [rng.permutation(features) for _ in range(tasks)]
    tests = [draw(1000, order) for order in orders]
    schema = NumpyStream(*tests[0]).get_schema()
    torch.manual_seed(seed)
    module = torch.nn.Sequential(torch.nn.Linear(features, 64), torch.nn.ReLU(), torch.nn.Linear(64, classes))
    learner = TorchLearner(schema, module, optimizer=functools.partial(torch.optim.Adam, lr=0.005),
                           replay=ReservoirReplay(replay, seed) if replay else None)

    def scores():
        return [float((learner.predict_batch(X) == y).mean()) for X, y in tests]

    baseline, matrix = scores(), []
    for order in orders:
        for x, y in zip(*draw(per_task, order)):
            learner.train(LabeledInstance(schema, x, int(y)))
        learner.flush()
        matrix.append(scores())
    return {"part": "forgetting", "replay": replay, "seed": seed, "tasks": tasks, "instances_per_task": per_task,
            "matrix": np.round(matrix, 3).tolist(), "baseline": np.round(baseline, 3).tolist(),
            **{k: round(v, 4) for k, v in continual_metrics(matrix, baseline=baseline).items()}}


# -- cost by device ----------------------------------------------------------------------------------------------
def device_part(device):
    import torch

    from fugaxml.deep import TorchLearner
    from fugaxml.stream import LabeledInstance, NumpyStream

    class Recurrent(torch.nn.Module):
        def __init__(self, sensors, hidden, layers, classes):
            super().__init__()
            self.lstm = torch.nn.LSTM(sensors, hidden, layers, batch_first=True)
            self.head = torch.nn.Linear(hidden, classes)

        def forward(self, x):
            return self.head(self.lstm(x)[0][:, -1])

    def dense(inputs, width, classes):
        return torch.nn.Sequential(torch.nn.Linear(inputs, width), torch.nn.ReLU(), torch.nn.Linear(width, width), torch.nn.ReLU(),
                                   torch.nn.Linear(width, classes))

    models = {  # name: (builder, features, input_shape)
        "lstm 16 (12x3)": (lambda: Recurrent(3, 16, 1, 4), 36, (12, 3)),
        "mlp 2x256 (64)": (lambda: dense(64, 256, 4), 64, None),
        "mlp 2x2048 (512)": (lambda: dense(512, 2048, 4), 512, None),
        "lstm 2x256 (64x16)": (lambda: Recurrent(16, 256, 2, 4), 1024, (64, 16)),
    }
    cuda = device.startswith("cuda")
    if not cuda:
        torch.set_num_threads(1)  # as in the other parts; modules this small are slower on several threads
    name = torch.cuda.get_device_name(torch.device(device)) if cuda else next(
        (line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), platform.machine())

    def clock():
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    for model, (build, features, shape) in models.items():
        rng = np.random.default_rng(0)
        X = rng.normal(size=(8192, features))
        y = rng.integers(4, size=len(X))
        schema = NumpyStream(X[:8], y[:8]).get_schema()
        instances = [LabeledInstance(schema, x, int(c)) for x, c in zip(X, y)]
        for update_every in (16, 256):
            for mixed in ((False, True) if cuda else (False,)):  # mixed precision is for GPUs
                torch.manual_seed(0)
                learner = TorchLearner(schema, build(), update_every=update_every, input_shape=shape, device=device, mixed_precision=mixed)
                for instance in instances[:512]:  # warm-up: allocations, cuDNN choices
                    learner.train(instance)
                learner.predict_batch(X[:1024])
                start = clock()
                for instance in instances[512:4608]:
                    learner.train(instance)
                train = 1e6 * (clock() - start) / 4096
                start = clock()
                for instance in instances[:1000]:
                    learner.predict(instance)
                one = 1e6 * (clock() - start) / 1000
                start = clock()
                for _ in range(3):
                    learner.predict_batch(X)
                block = 1e6 * (clock() - start) / (3 * len(X))
                # The same weights in float32: how far half precision moves the probabilities.
                half = learner.predict_proba_batch(X[:1024])
                learner.mixed_precision = False
                gap = float(np.abs(learner.predict_proba_batch(X[:1024]) - half).max()) if mixed else 0.0
                write({"part": "device", "device": device, "device_name": name, "torch": torch.__version__, "threads": torch.get_num_threads(),
                       "model": model, "parameters": sum(p.numel() for p in learner.module.parameters()), "update_every": update_every,
                       "mixed_precision": mixed, "train_us_per_instance": round(train, 1), "predict_us": round(one, 1),
                       "predict_batch_us_per_row": round(block, 2), "max_probability_gap_vs_float32": round(gap, 5)})


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "device":
        device_part(sys.argv[2])
        sys.exit()
    if part == "thresholds":
        run, jobs = machines_run, [("thresholds", name, 0.0, "mask", seed) for seed in range(SEEDS) for name in ("bce", "focal", "adaptive_focal")]
    elif part == "partial":
        run, jobs = machines_run, [("partial", "focal", hide, how, seed) for seed in range(SEEDS)
                                   for hide, how in ((0.0, "mask"), (0.5, "mask"), (0.5, "negative"))]
    elif part == "targets":
        run, jobs = targets_run, [(normalise, offset, spread, seed) for seed in range(SEEDS)
                                  for offset, spread in ((0.0, 1.0), (5000.0, 300.0)) for normalise in (False, True)]
    elif part == "forgetting":
        run, jobs = forgetting_run, [(replay, seed) for seed in range(SEEDS) for replay in (0, 1000)]
    with Pool(min(len(jobs), 8)) as pool:
        for row in pool.imap(run, jobs):
            write(row)
