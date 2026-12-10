"""Four research questions, each as an experiment against a baseline
(docs/reports/2026-12-10-foundation-research.md):

    python docs/reports/foundation/bench_research.py DEVICE OUT.json [experiment ...]

Experiments: "rank" (LoRA whose rank adapts), "plasticity" (what to do with
the head at a drift), "lwf" (Learning without Forgetting with a frozen
teacher) and "calibration" (a drift signal from calibration). Model
amazon/chronos-t5-tiny, LoRA at 1e-3 as in the earlier reports, seeds 1 to 3.

Each technique is implemented here, by patching a learner of the library,
so that nothing enters the stable API before it has shown a gain.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_adapt  # noqa: E402
from bench import make_stream  # noqa: E402

from fugaxml.drift.detectors import ADWIN  # noqa: E402
from fugaxml.foundation import DriftAwareFoundationLearner, FoundationModel, LoRA, OnlineAdapterLearner  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

DEVICE, OUT = sys.argv[1], sys.argv[2]
SEEDS = (1, 2, 3)
torch.set_num_threads(4)


def model():
    return FoundationModel.from_pretrained("amazon/chronos-t5-tiny", backend="torch", device=DEVICE)


def instances(X, y):
    for x, label in zip(X, y):
        yield type("I", (), {"x": x, "y_index": int(label)})


def prequential(learner, X, y):
    start, hits = time.perf_counter(), []
    for i in instances(X, y):
        hits.append(learner.predict(i) == i.y_index)
        learner.train(i)
    return np.array(hits), time.perf_counter() - start


def recovery(hits, change, level=0.9, window=100):
    """Instances after `change` until the accuracy over the last `window` reaches `level` (None if never)."""
    for end in range(change + window, len(hits) + 1):
        if hits[end - window:end].mean() >= level:
            return end - change
    return None


# -- 1. adaptive rank -----------------------------------------------------------------
def adaptive_rank(learner, target_rank, warmup=512):
    """Starts at the adapter's rank and, after `warmup` instances, keeps the
    `target_rank` x (number of adapted layers) components with the largest
    |b_i| |a_i| over the whole model; the others are set to zero and stay there."""
    state = {"seen": 0, "masks": None}
    train, move = learner.train, learner._move_weights

    def apply():
        with torch.no_grad():
            for m, mask in zip(learner._lora, state["masks"]):
                m.lora_a.mul_(mask[:, None])
                m.lora_b.mul_(mask[None, :])

    def train_and_prune(instance, *args, **kwargs):
        train(instance, *args, **kwargs)
        state["seen"] += 1
        if state["seen"] == warmup:
            importance = torch.stack([m.lora_b.detach().norm(dim=0) * m.lora_a.detach().norm(dim=1) for m in learner._lora])
            keep = target_rank * len(learner._lora)
            threshold = importance.flatten().sort(descending=True).values[keep - 1]
            state["masks"] = [(row >= threshold).float() for row in importance]
            state["ranks"] = [int(mask.sum()) for mask in state["masks"]]
            apply()

    def move_and_mask():
        move()
        if state["masks"] is not None:
            apply()

    learner.train, learner._move_weights = train_and_prune, move_and_mask
    return state


def rank(seed):
    streams = {"four classes, no drift": bench_adapt.task([0, 1, 2, 3], 3000, 100 + seed), "abrupt": make_stream("abrupt", seed=seed)[:2]}
    out = {}
    for stream_name, (X, y) in streams.items():
        schema = NumpyStream(X, y).get_schema()
        for name, r, target in [("head only", 0, None), ("fixed rank 2", 2, None), ("fixed rank 4", 4, None), ("fixed rank 8", 8, None),
                                ("adaptive, 8 to an average of 2", 8, 2), ("adaptive, 8 to an average of 4", 8, 4)]:
            adapter = LoRA(rank=r, alpha=2 * r) if r else None
            learner = DriftAwareFoundationLearner(schema, model(), ADWIN(), "continuous", adapter=adapter, learning_rate=1e-3, seed=seed)
            state = adaptive_rank(learner, target) if target else {}
            hits, seconds = prequential(learner, X, y)
            trained = sum(int(mask.sum()) * (m.lora_a.shape[1] + m.lora_b.shape[0]) for m, mask in zip(learner._lora, state["masks"])) if target \
                else sum(m.lora_a.numel() + m.lora_b.numel() for m in learner._lora)
            out[f"{stream_name} | {name}"] = {"accuracy": 100 * float(hits.mean()), "last_500": 100 * float(hits[-500:].mean()), "seconds": seconds,
                                             "adapter_parameters": trained, "ranks": state.get("ranks")}
    return out


# -- 2. plasticity --------------------------------------------------------------------
class EveryN:
    """A detector that fires every `n` instances, whatever it is given: false alarms on demand."""

    def __init__(self, n):
        self.n, self.seen = n, 0

    def add_element(self, value):
        self.seen += 1

    def detected_change(self):
        return self.seen % self.n == 0


def plasticity(seed):
    out = {}
    streams = {kind: make_stream(kind, seed=seed) for kind in ("abrupt", "gradual", "recurring", "incremental")}
    X, y = bench_adapt.task([0, 1, 2, 3], 3000, 200 + seed)
    streams["no drift, a false alarm every 500"] = (X, y, [])
    for stream_name, (X, y, changes) in streams.items():
        schema = NumpyStream(X, y).get_schema()
        for name, factor in [("keep the head (default)", None), ("reset the head", 0.0), ("shrink the head to a half", 0.5), ("shrink the head to a tenth", 0.1)]:
            actions = ("clear_replay", "boost_learning_rate") if factor is None else ("clear_replay", "reset_head", "boost_learning_rate")
            detector = EveryN(500) if not changes else ADWIN()
            learner = DriftAwareFoundationLearner(schema, model(), detector, "continuous", on_drift=actions,
                                                  adapter=LoRA(rank=8, alpha=16), learning_rate=1e-3, seed=seed)
            if factor:
                def shrink(learner=learner, factor=factor):
                    with torch.no_grad():
                        learner._head.weight.mul_(factor)
                        learner._head.bias.mul_(factor)
                learner._reset_head = shrink
            hits, seconds = prequential(learner, X, y)
            first = changes[0] if changes else None
            out[f"{stream_name} | {name}"] = {
                "accuracy": 100 * float(hits.mean()), "drifts": learner.telemetry["drifts"], "seconds": seconds,
                "after_first_change_300": 100 * float(hits[first:first + 300].mean()) if first else None,
                "recovery": recovery(hits, first) if first else None}
    return out


# -- 3. Learning without Forgetting ---------------------------------------------------
def with_teacher(learner, weight, old_classes):
    """After `snapshot()`, every step also pulls the outputs for `old_classes`
    on the new inputs towards those of the frozen snapshot (no stored data)."""
    state = {"teacher": None}
    losses = learner._losses

    def snapshot():
        state["teacher"] = {k: v.clone() for k, v in learner.adapter_state().items()}

    def losses_with_teacher(batch):
        if state["teacher"] is None:
            return losses(batch)
        student = {k: v.clone() for k, v in learner.adapter_state().items()}
        learner.load_adapter_state(state["teacher"])
        with torch.no_grad():
            then = learner._outputs(np.stack([x for x, _ in batch]))[:, old_classes]
        learner.load_adapter_state(student)
        out, each = losses(batch)
        return out, each + weight * ((out[:, old_classes] - then) ** 2).mean(dim=1)

    learner._losses = losses_with_teacher
    return snapshot


def lwf(seed):
    schema = NumpyStream(*bench_adapt.task([0, 1, 2, 3], 40, 0)).get_schema()
    A, B = bench_adapt.task([0, 1], 1000, 10 * seed + 1), bench_adapt.task([2, 3], 1000, 10 * seed + 2)
    hold_a, hold_b = bench_adapt.task([0, 1], 300, 10 * seed + 3), bench_adapt.task([2, 3], 300, 10 * seed + 4)
    held = lambda learner, data: 100 * float(np.mean([learner.predict(i) == i.y_index for i in instances(*data)]))  # noqa: E731
    out = {}
    for name, options, teacher in [
        ("no replay", dict(replay_buffer_size=0), 0), ("teacher 1, no replay", dict(replay_buffer_size=0), 1.0),
        ("teacher 10, no replay", dict(replay_buffer_size=0), 10.0), ("teacher 100, no replay", dict(replay_buffer_size=0), 100.0),
        ("reservoir 32", dict(replay_buffer_size=32), 0), ("reservoir 32 + distillation 1 (stored outputs)", dict(replay_buffer_size=32, distill=1.0), 0),
        ("reservoir 32 + teacher 10", dict(replay_buffer_size=32), 10.0),
    ]:
        learner = OnlineAdapterLearner(schema, model(), adapter=LoRA(rank=8, alpha=16), learning_rate=1e-3, seed=seed, **options)
        snapshot = with_teacher(learner, teacher, [0, 1]) if teacher else None
        start = time.perf_counter()
        for i in instances(*A):
            learner.train(i)
        learner.flush()
        a_before = held(learner, hold_a)
        if snapshot:
            snapshot()  # the end of task A
        for i in instances(*B):
            learner.train(i)
        learner.flush()
        out[name] = {"A_after_A": a_before, "A_after_B": held(learner, hold_a), "B_after_B": held(learner, hold_b), "seconds": time.perf_counter() - start}
    return out


# -- 4. calibration signal ------------------------------------------------------------
def calibration_signal(learner):
    """The detector is given |confidence - correct| of each prediction: how
    far the model's confidence in its answer is from whether it was right."""
    def signal(instance, prediction=None):
        if learner._last_x is None or not np.array_equal(learner._last_x, instance.x):
            learner.predict(instance)
        out = learner._last_output
        return abs(float(out.max()) - float(int(np.argmax(out)) == instance.y_index))

    learner._signal = signal


def calibration(seed):
    streams = {kind: make_stream(kind, seed=seed) for kind in ("abrupt", "gradual", "incremental")}
    XA, yA = bench_adapt.task([0, 1], 1500, 10 * seed + 5)
    XB, yB = bench_adapt.task([2, 3], 1500, 10 * seed + 6)
    streams["new classes at 1500"] = (np.concatenate([XA, XB]), np.concatenate([yA, yB]), [1500])
    X, y = bench_adapt.task([0, 1, 2, 3], 3000, 300 + seed)
    streams["no drift"] = (X, y, [3000])
    schema4 = NumpyStream(*bench_adapt.task([0, 1, 2, 3], 40, 0)).get_schema()
    out = {}
    for stream_name, (X, y, changes) in streams.items():
        schema = schema4 if stream_name == "new classes at 1500" else NumpyStream(X, y).get_schema()
        for name in ("error", "confidence", "calibration"):
            learner = DriftAwareFoundationLearner(schema, model(), ADWIN(), "continuous", signal="error" if name == "calibration" else name,
                                                  adapter=LoRA(rank=8, alpha=16), learning_rate=1e-3, seed=seed)
            if name == "calibration":
                calibration_signal(learner)
            hits, seconds = prequential(learner, X, y)
            detections, change = [e["instance"] for e in learner.events], changes[0]
            after = [d for d in detections if d >= change]
            out[f"{stream_name} | {name}"] = {
                "accuracy": 100 * float(hits.mean()), "detections_at": detections, "false_alarms_before_change": sum(d < change for d in detections),
                "delay": after[0] - change if after else None, "seconds": seconds}
    return out


if __name__ == "__main__":
    results = json.load(open(OUT)) if os.path.exists(OUT) else {"device": DEVICE, "torch": torch.__version__}
    experiments = {"rank": rank, "plasticity": plasticity, "lwf": lwf, "calibration": calibration}
    for name in sys.argv[3:] or list(experiments):
        results.setdefault(name, {})
        for seed in SEEDS:
            if str(seed) in results[name]:
                continue
            results[name][str(seed)] = experiments[name](seed)
            for key, value in results[name][str(seed)].items():
                print(name, seed, key, json.dumps(value, default=float), flush=True)
            json.dump(results, open(OUT, "w"), indent=1, default=float)
