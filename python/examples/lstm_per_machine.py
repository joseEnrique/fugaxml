"""A multi-label LSTM per machine, learning online from sensor readings.

Needs `pip install torch` (not a dependency of FugaxML). Guide: docs/deep-learning.md.

    python lstm_per_machine.py

Each machine sends readings of three sensors and can be in three failure
modes at once (the labels). A machine has its own `TorchLearner`, whose
LSTM reads the last 12 readings of that machine. Every reading is predicted
before its labels are learned.

The data are synthetic (`readings`): a failure mode is an episode of 10 to
20 readings in which one sensor drifts or shakes; machines differ in their
levels and in how often each mode happens.

It prints (17 seconds on one core):

    readings: 40000 machines: 4 steps per machine: [627, 624, 620, 628]
    share of positives: {'overheating': 0.108, 'bearing': 0.045, 'leak': 0.025}
    F1 per label: {'overheating': 81.4, 'bearing': 62.9, 'leak': 57.1}
    macro-F1: 67.1  Hamming loss: 2.70
"""
from collections import deque
from functools import partial

import numpy as np
import torch

STEPS, SENSORS, LABELS = 12, 3, ["overheating", "bearing", "leak"]
RATES = np.array([0.012, 0.004, 0.002])  # chance per reading that an episode of each mode starts (overheating is the common one)


def readings(machines: int = 4, n: int = 12000, seed: int = 0):
    """Yields `(machine, sensors, labels)`, `n` in all, machines in random order."""
    rng = np.random.default_rng(seed)
    level = rng.normal([70.0, 1.0, 5.0], [4.0, 0.1, 0.3], size=(machines, SENSORS))
    rate = RATES * rng.uniform(0.5, 1.5, size=(machines, len(LABELS)))
    left = np.zeros((machines, len(LABELS)), dtype=int)   # readings left of each episode
    age = np.zeros((machines, len(LABELS)), dtype=int)    # readings since it started
    for _ in range(n):
        m = int(rng.integers(machines))
        starts = (left[m] == 0) & (rng.random(len(LABELS)) < rate[m])
        left[m][starts], age[m][starts] = rng.integers(10, 21, starts.sum()), 0
        on = left[m] > 0
        x = level[m] + rng.normal(0.0, [1.0, 0.05, 0.1])
        x[0] += on[0] * 0.6 * age[m][0]                 # temperature climbs
        x[1] += on[1] * rng.normal(0.0, 0.25)           # vibration shakes
        x[2] -= on[2] * 0.06 * age[m][2]                # pressure falls slowly
        yield m, x, (on & (age[m] >= 3)).astype(int)    # a mode is labelled once it has lasted three readings
        age[m] += on
        left[m] -= on


class Recurrent(torch.nn.Module):
    """Defined at the top of the file so that a checkpoint can name it."""

    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(SENSORS, 16, batch_first=True)
        self.head = torch.nn.Linear(16, len(LABELS))

    def forward(self, x):                               # (batch, STEPS, SENSORS)
        x = x - x[:, :1]                                # relative to the oldest reading of the window: levels differ by machine
        return self.head(self.lstm(x)[0][:, -1])


def run(loss=None, machines: int = 4, n: int = 12000, seed: int = 0):
    """Runs the stream; returns `(labels, probabilities, learners)` in arrival order."""
    from fugaxml.deep import TorchLearner
    from fugaxml.foundation.replay import ReservoirReplay
    from fugaxml.stream import MultiLabelInstance, MultiLabelSchema

    schema = MultiLabelSchema([f"{s}_{t}" for t in range(STEPS) for s in ("temperature", "vibration", "pressure")], LABELS)
    scale = np.array([1.0, 0.05, 0.1])                  # the noise of each sensor, known from the maker
    learners, history, truth, given = {}, {}, [], []
    for m, x, y in readings(machines, n, seed):
        if m not in learners:
            torch.manual_seed(seed * 1000 + m)          # the same first weights whatever the loss
            learners[m] = TorchLearner(
                schema, Recurrent(), loss=loss() if loss else None, optimizer=partial(torch.optim.Adam, lr=0.005),
                update_every=16, replay=ReservoirReplay(256, seed), input_shape=(STEPS, SENSORS))
            history[m] = deque([x / scale] * STEPS, maxlen=STEPS)
        history[m].append(x / scale)
        instance = MultiLabelInstance(schema, np.concatenate(history[m]), y)
        given.append(learners[m].predict_proba(instance))  # first the prediction
        learners[m].train(instance)                        # then the labels
        truth.append(y)
    return np.array(truth), np.array(given), learners


if __name__ == "__main__":
    from fugaxml.evaluation import MultiLabelEvaluator

    from fugaxml.deep import FocalLoss

    torch.set_num_threads(1)                            # a network this small is slower on several threads
    truth, given, learners = run(FocalLoss, n=40000)    # rare labels: see docs/reports/2026-12-22-deep-learning.md
    evaluator = MultiLabelEvaluator()
    for y, p in zip(truth[4000:], given[4000:]):        # the first 4,000 readings are the start from nothing
        evaluator.update(y, (p >= 0.5).astype(int))
    print("readings:", len(truth), "machines:", len(learners), "steps per machine:", [l.telemetry["updates"] for l in learners.values()])
    print("share of positives:", dict(zip(LABELS, truth.mean(axis=0).round(3).tolist())))
    print("F1 per label:", dict(zip(LABELS, evaluator.per_label_f1().round(1).tolist())))
    print("macro-F1: %.1f  Hamming loss: %.2f" % (evaluator.macro_f1(), evaluator.hamming_loss()))
