"""fugaxml.deep: any PyTorch module as an online learner."""
import functools
import subprocess
import sys

import numpy as np
import pytest

from fugaxml._checkpoint import load_learner, save_learner
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream import MultiLabelNumpyStream, NumpyStream

torch = pytest.importorskip("torch")

from fugaxml.deep import AdaptiveFocalLoss, FocalLoss, TorchLearner  # noqa: E402
from fugaxml.foundation.replay import ClassBalancedReplay, PrioritizedReplay, ReservoirReplay  # noqa: E402


class Recurrent(torch.nn.Module):
    """An LSTM over `(steps, sensors)` with dropout, so that a step draws random numbers."""

    def __init__(self, sensors, outputs):
        super().__init__()
        self.lstm = torch.nn.LSTM(sensors, 12, batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(12, outputs))

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1])


def dense(inputs, outputs):
    return torch.nn.Sequential(torch.nn.Linear(inputs, 24), torch.nn.ReLU(), torch.nn.Linear(24, outputs))


def data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    return X, rng


def test_it_learns_classes_values_and_labels():
    X, rng = data()
    y = (X[:, 0] * X[:, 1] > 0).astype(int)  # not linear
    torch.manual_seed(0)
    stream = NumpyStream(X, y)
    learner = TorchLearner(stream.get_schema(), dense(8, 2), optimizer=functools.partial(torch.optim.Adam, lr=0.01), replay=ClassBalancedReplay(256))
    results = prequential_evaluation(stream, learner, window_size=500)
    assert results.windowed.accuracy()[-1] > 85
    assert learner.telemetry["updates"] == 1500 // 16 and len(learner._pending) == 1500 % 16
    learner.flush()
    assert not learner._pending and learner.telemetry["updates"] == 1500 // 16 + 1

    target = np.sin(X[:, 0]) + X[:, 1] ** 2
    torch.manual_seed(0)
    stream = NumpyStream(X, target, target_type="numeric")
    learner = TorchLearner(stream.get_schema(), dense(8, 1), optimizer=functools.partial(torch.optim.Adam, lr=0.01), update_every=8, gradient_clip=5.0)
    errors = []
    for instance in stream:
        errors.append(abs(learner.predict(instance) - instance.y_value))
        learner.train(instance)
    assert np.mean(errors[-300:]) < 0.5 * np.mean(errors[:300])

    Y = np.stack([X[:, 0] > 0, X[:, 1] * X[:, 2] > 0, X[:, 3] > 0.5], axis=1).astype(int)
    torch.manual_seed(0)
    stream = MultiLabelNumpyStream(X, Y)
    learner = TorchLearner(stream.get_schema(), dense(8, 3), optimizer=functools.partial(torch.optim.Adam, lr=0.01))
    results = prequential_evaluation(stream, learner, window_size=500)
    assert results.windowed.macro_f1()[-1] > 70
    instance = next(iter(MultiLabelNumpyStream(X, Y)))
    proba = learner.predict_proba(instance)
    assert proba.shape == (3,) and learner.predict(instance).tolist() == (proba >= 0.5).astype(int).tolist()
    learner.thresholds = np.array([0.0, 1.1, 0.5])
    assert learner.predict(instance)[:2].tolist() == [1, 0]
    with pytest.raises(ValueError, match="ClassBalancedReplay"):
        TorchLearner(stream.get_schema(), dense(8, 3), replay=ClassBalancedReplay(64))


def windows(n=420, steps=6, sensors=3):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(n, steps, sensors))
    Y = np.stack([X[:, -1, 0] > X[:, 0, 0], X[:, :, 1].mean(axis=1) > 0.3, X[:, :, 2].std(axis=1) > 1.3], axis=1).astype(int)
    return MultiLabelNumpyStream(X.reshape(n, -1), Y), (steps, sensors)


def recurrent_learner(schema, shape):
    torch.manual_seed(3)
    return TorchLearner(schema, Recurrent(shape[1], 3), loss=AdaptiveFocalLoss(), optimizer=functools.partial(torch.optim.Adam, lr=0.01),
                        update_every=16, replay=PrioritizedReplay(64), input_shape=shape)


def test_a_learner_stopped_in_the_middle_of_a_batch_continues_the_same(tmp_path):
    stream, shape = windows()
    instances = list(stream)
    whole = recurrent_learner(stream.get_schema(), shape)
    expected = []
    for instance in instances:
        expected.append(whole.predict_proba(instance))
        whole.train(instance)

    first = recurrent_learner(stream.get_schema(), shape)
    got = []
    for instance in instances[:203]:  # 203 = 12 batches and 11 instances waiting
        got.append(first.predict_proba(instance))
        first.train(instance)
    assert len(first._pending) == 11
    first.thresholds[1] = 0.3
    first.save_checkpoint(tmp_path / "learner.pt")
    del first
    torch.manual_seed(999)  # another process would not share the generator
    resumed = TorchLearner.from_checkpoint(tmp_path / "learner.pt")
    assert len(resumed._pending) == 11 and resumed.thresholds[1] == 0.3 and resumed.telemetry["updates"] == 12
    for instance in instances[203:]:
        got.append(resumed.predict_proba(instance))
        resumed.train(instance)
    assert np.array_equal(np.array(got), np.array(expected)), "bit for bit the predictions of the run that was not stopped"
    assert torch.equal(resumed.loss.rate, whole.loss.rate), "the loss kept its state"

    saved = save_learner(resumed, str(tmp_path / "inside-a-session"))  # what DelayedLabels.save_checkpoint does with its learner
    assert saved["how"] == "save_checkpoint"
    again = load_learner(saved, str(tmp_path / "inside-a-session"))
    assert np.array_equal(again.predict_proba(instances[0]), resumed.predict_proba(instances[0]))


def test_what_cannot_be_pickled_is_asked_for():
    import os
    import tempfile

    X, _ = data(64)
    stream = NumpyStream(X, (X[:, 0] > 0).astype(int))
    make = lambda parameters: torch.optim.SGD(parameters, lr=0.1)  # noqa: E731
    learner = TorchLearner(stream.get_schema(), dense(8, 2), optimizer=make, replay=ReservoirReplay(16))
    instances = list(stream)
    for instance in instances:
        learner.train(instance)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "learner.pt")
        learner.save_checkpoint(path)
        with pytest.raises(ValueError, match="optimizer of this checkpoint could not be pickled"):
            TorchLearner.from_checkpoint(path)
        resumed = TorchLearner.from_checkpoint(path, optimizer=make, module=dense(8, 2))  # a new module gets the saved weights
        assert np.array_equal(resumed.predict_proba(instances[0]), learner.predict_proba(instances[0]))
        with pytest.raises(ValueError, match="not a TorchLearner checkpoint"):
            torch.save({"format": 1, "learner": "Other"}, path)
            TorchLearner.from_checkpoint(path)


def test_focal_losses():
    rng = torch.Generator().manual_seed(0)
    out, y = torch.randn(40, 3, generator=rng), (torch.rand(40, 3, generator=rng) < 0.3).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none")
    assert torch.allclose(FocalLoss(gamma=0)(out, y), bce)
    p = torch.sigmoid(out)
    p_true = torch.where(y == 1, p, 1 - p)
    by_hand = -torch.where(y == 1, 0.25, 0.75) * (1 - p_true) ** 2 * torch.log(p_true)  # the formula of the paper
    assert torch.allclose(FocalLoss(gamma=2, alpha=0.25)(out, y), by_hand, atol=1e-6)

    loss = AdaptiveFocalLoss(gamma=0, decay=0.5, floor=0.05)
    rare = torch.zeros(100, 2)
    rare[:10, 0] = 1  # label 0 is positive one time in ten; label 1 never
    values = loss(torch.zeros(100, 2), rare)
    assert torch.allclose(loss.rate, torch.tensor([0.1, 0.0]))
    assert torch.allclose(values[0, 0] / values[99, 0], torch.tensor(9.0)), "positives of a label seen 1 in 10 weigh 9 times its negatives"
    assert torch.allclose(values[0, 1], 0.05 * bce.new_tensor(2.0).log()), "a label never positive keeps the floor, not zero"
    loss(torch.zeros(100, 2), torch.ones(100, 2))
    assert torch.allclose(loss.rate, torch.tensor([0.55, 0.5])), "the rate follows the stream"


def test_fugaxml_works_without_pytorch():
    code = """
import sys
sys.modules["torch"] = None  # as if it were not installed
import numpy as np
import fugaxml, fugaxml.deep, fugaxml.foundation, fugaxml.evaluation
from fugaxml.classifier import HoeffdingTree
from fugaxml.stream import NumpyStream
X = np.random.default_rng(0).normal(size=(300, 4))
stream = NumpyStream(X, (X[:, 0] > 0).astype(int))
results = fugaxml.evaluation.prequential_evaluation(stream, HoeffdingTree(stream.get_schema()))
assert results.cumulative.accuracy() > 60
try:
    fugaxml.deep.TorchLearner(stream.get_schema(), None)
except ImportError as error:
    assert "pip install torch" in str(error)
else:
    raise SystemExit("no error without PyTorch")
print("fine")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "fine", done.stderr


def test_the_example_of_a_network_per_machine_runs():
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
    try:
        import lstm_per_machine as example
    finally:
        sys.path.pop(0)
    truth, given, learners = example.run(FocalLoss, machines=3, n=600, seed=1)
    assert truth.shape == given.shape == (600, 3) and len(learners) == 3
    assert sum(learner.telemetry["updates"] * 16 + len(learner._pending) for learner in learners.values()) == 600
